"""
Exchange & AI settings API — get/set OKX credentials (paper/live split), AI config, test connections.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx
import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from config.settings import (
    CLOUD_LOW_FREQUENCY_ROUTE_CATALOG,
    ENSEMBLE_TRADER_NAME,
    _is_target_local_model_config,
    settings,
)
from core.model_runtime import (
    HIGH_RISK_REVIEW_TOKEN_CAP,
    HIGH_RISK_REVIEW_TOKEN_FLOOR,
    apply_non_thinking_request_controls,
    provider_non_thinking_extra_body,
    supports_provider_thinking_disable,
)
from core.phase3_model_contract import PHASE3_TARGET_MODEL_ID
from core.safe_output import safe_error_text
from core.secret_utils import is_masked_secret, mask_secret
from core.url_safety import normalize_http_base_url
from services.cloud_reviewer_verification import (
    load_cloud_reviewer_verification,
    save_cloud_reviewer_verification,
)
from services.entry_high_risk_review import validate_cloud_reviewer_route
from services.high_risk_review_service import cloud_reviewer_auth_headers
from services.model_server_config import (
    ModelServerConfigError,
    ModelServerConfigNotConfigured,
    build_model_server_info_from_update,
    get_model_server_settings_public,
    load_model_server_info_from_secure_settings,
    save_model_server_settings,
)
from services.okx_error_classifier import (
    is_okx_temporary_service_error,
    okx_temporary_service_error_message,
)
from services.secure_runtime_config import (
    scrub_ai_model_env,
    secure_ai_model_key,
    set_runtime_secret,
    strip_secret_env_updates,
)
from services.server_monitor_status import ServerMonitorStatusService, clear_server_monitor_cache
from services.trading_params import DEFAULT_TRADING_PARAMS
from web_dashboard.api import dashboard as _dash

router = APIRouter()
logger = structlog.get_logger(__name__)
_OKX_BALANCE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_OKX_BALANCE_ERROR_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_OKX_BALANCE_LOCKS: dict[str, asyncio.Lock] = {}
_OKX_BALANCE_TTL_SECONDS = 60.0
_OKX_BALANCE_STALE_SECONDS = 300.0
_OKX_BALANCE_ERROR_TTL_SECONDS = 5.0
_OKX_BALANCE_INITIALIZE_TIMEOUT_SECONDS = 5.0
_OKX_BALANCE_READ_TIMEOUT_SECONDS = 5.0
_MODEL_CONNECTION_ERROR_LIMIT = 700


# ── Request models ──


class OKXSettingsRequest(BaseModel):
    mode: str  # "paper" or "live"
    api_key: str | None = None
    api_secret: str | None = None
    passphrase: str | None = None


class OKXTestRequest(BaseModel):
    mode: str = "paper"  # "paper" or "live"


class AIModelRequest(BaseModel):
    name: str
    api_base: str | None = None
    api_key: str | None = None
    model: str | None = None
    execution_mode: str = "paper"  # "paper" or "live"


class AIModelTestRequest(BaseModel):
    name: str | None = None  # look up by name in settings.ai_models
    api_base: str | None = None
    api_key: str | None = None
    model: str | None = None


class ExecutionAccountRequest(BaseModel):
    account_name: str | None = None


class ModelServerSettingsRequest(BaseModel):
    host: str | None = None
    port: int | None = None
    username: str | None = None
    password: str | None = None


class CloudReviewerSettingsRequest(BaseModel):
    enabled: bool = True
    api_base: str = ""
    api_key: str | None = None
    model: str = ""
    revision: str = ""


class CloudReviewerTestRequest(BaseModel):
    api_base: str | None = None
    api_key: str | None = None
    model: str | None = None
    revision: str | None = None


# ── Helpers ──


def _masked(m: dict) -> dict:
    """Return a copy with api_key masked."""
    mc = dict(m)
    mc["api_key"] = mask_secret(mc.get("api_key", ""))
    return mc


def _is_masked_secret(value: str | None) -> bool:
    return is_masked_secret(value)


def _normalize_api_base_or_400(
    value: str | None,
    *,
    field_name: str,
    allow_empty: bool = True,
) -> str:
    try:
        return normalize_http_base_url(
            value,
            field_name=field_name,
            allow_empty=allow_empty,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=safe_error_text(exc)) from exc


def _connection_error_text(value: Any) -> str:
    return safe_error_text(value, limit=_MODEL_CONNECTION_ERROR_LIMIT)


def _clear_model_training_registry_cache() -> None:
    from web_dashboard.api.model_training_status import clear_model_training_registry_cache

    clear_model_training_registry_cache()


def _model_server_error(exc: Exception) -> str:
    return safe_error_text(exc, limit=500)


def _cloud_reviewer_payload() -> dict[str, Any]:
    base = str(settings.high_risk_review_api_base or "").strip()
    model = str(settings.high_risk_review_model or "").strip()
    revision = str(getattr(settings, "high_risk_review_model_revision", "") or "").strip()
    valid, reason = validate_cloud_reviewer_route(
        base,
        model,
        revision,
        settings.high_risk_review_api_key,
    )
    parsed = urlsplit(base) if base else None
    verification = load_cloud_reviewer_verification(
        api_base=base,
        model=model,
        revision=revision,
        api_key=settings.high_risk_review_api_key,
    )
    routes = []
    for item in CLOUD_LOW_FREQUENCY_ROUTE_CATALOG:
        route = dict(item)
        route_id = str(route.get("id") or "")
        if route_id == "high_risk_review":
            # Only the independent public reviewer depends on cloud identity.
            # Local consultation and collector routes must not inherit its
            # configured state in the admin matrix.
            route["configured"] = bool(valid)
            route["active"] = bool(valid and settings.high_risk_review_enabled)
            route["provider"] = parsed.netloc if parsed and parsed.netloc else None
            route["model"] = model or None
            route["revision"] = revision or None
        elif route_id == "deep_consultation":
            route["configured"] = True
            route["active"] = True
            route["provider"] = "BB target inference"
            route["model"] = "qwen3.8-27b"
            route["revision"] = None
        elif route_id == "news_event_review":
            route["configured"] = True
            route["active"] = True
            route["provider"] = "collector"
            route["model"] = None
            route["revision"] = None
        else:
            route["configured"] = False
            route["active"] = False
        routes.append(route)
    return {
        "enabled": bool(settings.high_risk_review_enabled),
        "api_base": base,
        "api_key": mask_secret(settings.high_risk_review_api_key),
        "has_api_key": bool(settings.high_risk_review_api_key),
        "model": model,
        "revision": revision,
        "effective_revision": revision or "provider-managed",
        "revision_required": False,
        "route_valid": valid,
        "route_error": reason or None,
        "provider": parsed.netloc if parsed and parsed.netloc else None,
        "connection_verified": bool(verification.get("connection_verified")),
        "verification_status": verification.get("status"),
        "verified_at": verification.get("verified_at"),
        "last_test_latency_ms": verification.get("latency_ms"),
        "identity_source": verification.get("identity_source"),
        "low_frequency_routes": routes,
    }


def _cloud_reviewer_candidate(req: CloudReviewerSettingsRequest | CloudReviewerTestRequest) -> tuple[str, str, str, str]:
    base = req.api_base if req.api_base is not None else settings.high_risk_review_api_base
    api_base = _normalize_api_base_or_400(base, field_name="High-risk review API base")
    supplied_key = req.api_key.strip() if req.api_key is not None else ""
    api_key = (
        settings.high_risk_review_api_key
        if not supplied_key or _is_masked_secret(supplied_key)
        else supplied_key
    )
    model = (req.model if req.model is not None else settings.high_risk_review_model).strip()
    revision = (
        req.revision
        if req.revision is not None
        else getattr(settings, "high_risk_review_model_revision", "")
    ).strip()
    return api_base, api_key, model, revision


def _okx_mode_label(mode: str) -> str:
    return "OKX 实盘账户" if mode == "live" else "OKX 模拟盘账户"


def _empty_okx_snapshot(mode: str) -> dict[str, Any]:
    return {
        "available_balance": None,
        "used_balance": None,
        "total_balance": None,
        "cash_balance": None,
        "equity_balance": None,
        "allocatable_balance": None,
        "balance_error": None,
        "balance_source": _okx_mode_label(mode),
    }


def _okx_balance_error_text(exc: Exception) -> str:
    error = _connection_error_text(exc)
    lower = error.lower()
    if is_okx_temporary_service_error(error):
        return (
            "OKX 返回错误码 50001：余额接口临时不可用，"
            "当前优先显示最近一次成功快照，系统会自动重试。"
        )
    if isinstance(exc, TimeoutError) or error in ("TimeoutError", "") or "timed out" in lower:
        return "OKX 余额响应超时，已优先返回缓存数据"
    return f"OKX 余额查询失败: {error}"


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_optional_float(*values: Any) -> float | None:
    for value in values:
        parsed = _optional_float(value)
        if parsed is not None:
            return parsed
    return None


def _okx_balance_result_from_raw_snapshot(
    mode: str,
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    result = _empty_okx_snapshot(mode)
    available = _first_optional_float(snapshot.get("free"), snapshot.get("available_balance"))
    used = _first_optional_float(snapshot.get("used"), snapshot.get("used_balance"))
    total = _first_optional_float(snapshot.get("total"), snapshot.get("total_balance"))
    cash = _first_optional_float(snapshot.get("cash"), snapshot.get("cash_balance"), total)
    equity = _first_optional_float(snapshot.get("equity"), snapshot.get("equity_balance"), total)
    allocatable = _first_optional_float(
        snapshot.get("allocatable"),
        snapshot.get("allocatable_balance"),
        equity,
        total,
        available,
    )
    result.update(
        {
            "available_balance": available,
            "used_balance": used,
            "total_balance": total,
            "cash_balance": cash,
            "equity_balance": equity,
            "allocatable_balance": allocatable,
            "balance_source": snapshot.get("balance_source") or _okx_mode_label(mode),
        }
    )
    if snapshot.get("stale"):
        result["stale"] = True
        result["stale_age_seconds"] = snapshot.get("stale_age_seconds")
    for key in ("balance_status", "refresh_in_progress", "source"):
        if key in snapshot:
            result[key] = snapshot.get(key)
    if snapshot.get("error") or snapshot.get("balance_error"):
        result["balance_error"] = snapshot.get("balance_error") or snapshot.get("error")
        result["error_cached"] = bool(snapshot.get("error_cached"))
    return result


def _cached_okx_snapshot(
    mode: str,
    *,
    allow_stale: bool,
    error: str | None = None,
) -> dict[str, Any] | None:
    cached = _OKX_BALANCE_CACHE.get(mode)
    if not cached:
        return None
    cached_at, cached_value = cached
    age_seconds = time.time() - cached_at
    ttl_seconds = _OKX_BALANCE_STALE_SECONDS if allow_stale else _OKX_BALANCE_TTL_SECONDS
    if age_seconds > ttl_seconds:
        return None
    result = copy.deepcopy(cached_value)
    if allow_stale and age_seconds > _OKX_BALANCE_TTL_SECONDS:
        result["stale"] = True
        result["stale_age_seconds"] = round(age_seconds, 3)
    if error:
        result["balance_error"] = error
        result["error_cached"] = True
    return result


def _clear_okx_snapshot_caches(mode: str) -> None:
    mode = "live" if mode == "live" else "paper"
    _OKX_BALANCE_CACHE.pop(mode, None)
    _OKX_BALANCE_ERROR_CACHE.pop(mode, None)
    for cache_name in (
        "_dashboard_okx_balance_cache",
        "_dashboard_okx_balance_error_cache",
        "_dashboard_okx_position_cache",
        "_dashboard_okx_position_error_cache",
        "_exchange_mark_cache",
        "_exchange_open_symbol_cache",
    ):
        cache = getattr(_dash, cache_name, None)
        if isinstance(cache, dict):
            cache.pop(mode, None)


def _make_okx_executor(cls: Any, mode: str):
    """Create OKX executor in lightweight-balance mode, compatible with test doubles."""
    try:
        return cls(mode=mode, load_markets_on_initialize=False)
    except TypeError:
        return cls(mode=mode)


def _trading_service_cached_okx_snapshot(mode: str) -> dict[str, Any] | None:
    trading_service = getattr(_dash, "_trading_service", None)
    if not trading_service:
        return None
    peeker = getattr(trading_service, "peek_okx_balance_snapshot_for_mode", None)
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


def _dashboard_cached_okx_snapshot(mode: str, *, allow_stale: bool) -> dict[str, Any] | None:
    selected_mode = "live" if mode == "live" else "paper"
    cached = getattr(_dash, "_dashboard_okx_balance_cache", {}).get(selected_mode)
    if not cached:
        return None
    cached_at, cached_snapshot = cached
    age_seconds = (datetime.now(UTC) - cached_at).total_seconds()
    ttl_seconds = _OKX_BALANCE_STALE_SECONDS if allow_stale else _OKX_BALANCE_TTL_SECONDS
    if age_seconds > ttl_seconds:
        return None
    snapshot = copy.deepcopy(cached_snapshot)
    if allow_stale and age_seconds > _OKX_BALANCE_TTL_SECONDS:
        snapshot["stale"] = True
        snapshot["stale_age_seconds"] = round(age_seconds, 3)
    return snapshot


async def _get_okx_usdt_snapshot(mode: str, force: bool = False) -> dict[str, Any]:
    """Fetch the real OKX USDT balance snapshot for paper/demo or live mode."""
    mode = "live" if mode == "live" else "paper"
    result = _empty_okx_snapshot(mode)

    creds = settings.get_okx_credentials(mode)
    if not creds.get("api_key"):
        result["balance_error"] = "未配置 OKX API Key"
        result["balance_status"] = "not_configured"
        return result

    cached = _cached_okx_snapshot(mode, allow_stale=False)
    if cached and not force:
        return cached

    cached_error = _OKX_BALANCE_ERROR_CACHE.get(mode)
    if cached_error and not force:
        cached_at, cached_value = cached_error
        if time.time() - cached_at <= _OKX_BALANCE_ERROR_TTL_SECONDS:
            stale = _cached_okx_snapshot(
                mode,
                allow_stale=True,
                error=cached_value.get("balance_error"),
            )
            return stale or copy.deepcopy(cached_value)

    lock = _OKX_BALANCE_LOCKS.setdefault(mode, asyncio.Lock())
    async with lock:
        cached = _cached_okx_snapshot(mode, allow_stale=False)
        if cached and not force:
            return cached

        if not force:
            shared_snapshot = _trading_service_cached_okx_snapshot(mode)
            if shared_snapshot:
                normalized = _okx_balance_result_from_raw_snapshot(mode, shared_snapshot)
                if not (
                    shared_snapshot.get("stale")
                    or shared_snapshot.get("error")
                    or shared_snapshot.get("balance_error")
                ):
                    _OKX_BALANCE_CACHE[mode] = (time.time(), copy.deepcopy(normalized))
                    _OKX_BALANCE_ERROR_CACHE.pop(mode, None)
                return normalized

            dashboard_cached = _dashboard_cached_okx_snapshot(mode, allow_stale=True)
            if dashboard_cached:
                normalized = _okx_balance_result_from_raw_snapshot(mode, dashboard_cached)
                if not (
                    dashboard_cached.get("stale")
                    or dashboard_cached.get("error")
                    or dashboard_cached.get("balance_error")
                ):
                    _OKX_BALANCE_CACHE[mode] = (time.time(), copy.deepcopy(normalized))
                    _OKX_BALANCE_ERROR_CACHE.pop(mode, None)
                return normalized

            dashboard_snapshot = await _dash._get_dashboard_okx_account_snapshot(mode)
            if isinstance(dashboard_snapshot, dict) and dashboard_snapshot:
                normalized = _okx_balance_result_from_raw_snapshot(mode, dashboard_snapshot)
                if not (
                    dashboard_snapshot.get("stale")
                    or dashboard_snapshot.get("error")
                    or dashboard_snapshot.get("balance_error")
                    or dashboard_snapshot.get("refresh_in_progress")
                ):
                    _OKX_BALANCE_CACHE[mode] = (time.time(), copy.deepcopy(normalized))
                    _OKX_BALANCE_ERROR_CACHE.pop(mode, None)
                return normalized

        from executor.okx_executor import OKXExecutor

        executor = _make_okx_executor(OKXExecutor, mode)
        try:
            async def fetch_snapshot() -> dict[str, Any]:
                await asyncio.wait_for(
                    executor.initialize(),
                    timeout=_OKX_BALANCE_INITIALIZE_TIMEOUT_SECONDS,
                )
                snapshot = await asyncio.wait_for(
                    executor.get_balance_snapshot("USDT"),
                    timeout=_OKX_BALANCE_READ_TIMEOUT_SECONDS,
                )
                if snapshot.get("error"):
                    raise RuntimeError(_connection_error_text(snapshot.get("error")))
                return snapshot

            snapshot = await fetch_snapshot()
            normalized = _okx_balance_result_from_raw_snapshot(mode, snapshot)
            _OKX_BALANCE_CACHE[mode] = (time.time(), copy.deepcopy(normalized))
            _OKX_BALANCE_ERROR_CACHE.pop(mode, None)
            return normalized
        except Exception as exc:
            error_text = _okx_balance_error_text(exc)
            stale = _cached_okx_snapshot(mode, allow_stale=True, error=error_text)
            failure = {**result, "balance_error": error_text, "error_cached": True}
            _OKX_BALANCE_ERROR_CACHE[mode] = (time.time(), copy.deepcopy(failure))
            return stale or failure
        finally:
            try:
                await executor.shutdown()
            except Exception as exc:
                logger.debug(
                    "OKX executor shutdown failed after balance snapshot",
                    mode=mode,
                    error=_connection_error_text(exc),
                )


async def _get_okx_usdt_balance(mode: str, force: bool = False) -> float | None:
    """Fetch OKX USDT account equity/balance for allocation validation."""
    snapshot = await _get_okx_usdt_snapshot(mode, force=force)
    if snapshot.get("balance_error"):
        return None
    return snapshot.get("allocatable_balance")


async def _paper_execution_account_summary() -> dict:
    """Return no synthetic account balance for OKX-backed paper mode."""
    return {
        "available_balance": None,
        "current_balance": None,
        "wallet_balance": None,
        "equity": None,
        "initial_balance": None,
        "used_margin": 0.0,
        "unrealized_pnl": 0.0,
        "total_pnl": None,
        "total_pnl_pct": None,
    }


async def _execution_account_status(mode: str) -> dict:
    mode = "live" if mode == "live" else "paper"
    cfg = settings.get_execution_account_config(mode)
    pnl_summary = await _dash._get_execution_pnl_summary(mode)
    okx_snapshot = await _get_okx_usdt_snapshot(mode)
    okx_available = okx_snapshot.get("available_balance")
    okx_allocatable = okx_snapshot.get("allocatable_balance")
    okx_balance_available = bool(
        okx_snapshot.get("equity_balance")
        or okx_snapshot.get("total_balance")
        or okx_allocatable
        or okx_available
    )
    account_equity = float(
        okx_snapshot.get("equity_balance")
        or okx_snapshot.get("total_balance")
        or okx_allocatable
        or okx_available
        or 0.0
    ) if okx_balance_available else 0.0
    okx_pnl = _dash._okx_equity_pnl_from_snapshot(
        current_equity=account_equity if okx_balance_available else None,
        pnl_summary=pnl_summary,
    )
    open_positions = max(int(pnl_summary.get("open_positions") or 0), 0)
    position_margin_used = (
        max(float(pnl_summary.get("used_margin") or 0.0), 0.0)
        if open_positions > 0
        else 0.0
    )
    pause_reason = None
    entry_pause_reason = None
    market_analysis_pause_reason = None
    if _dash._trading_service and _dash.mode_manager.mode.value == mode:
        service = _dash._trading_service
        entry_pause_reason = getattr(service, "_entry_pause_reasons", {}).get(
            ENSEMBLE_TRADER_NAME
        )
        market_analysis_pause_reason = getattr(service, "_new_pair_pause_reasons", {}).get(
            ENSEMBLE_TRADER_NAME
        )
        pause_reason = entry_pause_reason or market_analysis_pause_reason
    if _dash.mode_manager.is_paused and not entry_pause_reason:
        entry_pause_reason = "当前执行账户已暂停投资：停止新开仓和新订单提交，已有仓位继续复盘直到触发正常平仓。"
        pause_reason = pause_reason or entry_pause_reason
    if okx_snapshot.get("balance_error") and not pause_reason and not okx_balance_available:
        pause_reason = (
            f"未同步到 {okx_snapshot.get('balance_source')} 的实际余额，暂停分析新的交易对。"
        )
        market_analysis_pause_reason = market_analysis_pause_reason or pause_reason
        entry_pause_reason = entry_pause_reason or pause_reason
    blocking_balance_error = (
        okx_snapshot.get("balance_error") if not okx_balance_available else None
    )
    balance_warning = okx_snapshot.get("balance_error") if okx_balance_available else None
    status = dict(cfg)
    status.update(
        {
            "allocated_balance": None,
            "account_balance_source_value": account_equity,
            "account_equity": account_equity,
            "available_balance": okx_available,
            "equity": okx_snapshot.get("total_balance"),
            "used_margin": position_margin_used,
            "position_margin_used": position_margin_used,
            "open_positions": open_positions,
            "unrealized_pnl": pnl_summary.get("unrealized_pnl", 0.0),
            "realized_profit": pnl_summary.get("realized_profit", 0.0),
            "realized_loss": pnl_summary.get("realized_loss", 0.0),
            "realized_pnl": pnl_summary.get("realized_pnl", 0.0),
            "today_realized_profit": pnl_summary.get("today_realized_profit", 0.0),
            "today_realized_loss": pnl_summary.get("today_realized_loss", 0.0),
            "today_realized_pnl": pnl_summary.get("today_realized_pnl", 0.0),
            "today_closed_realized_profit": pnl_summary.get("today_closed_realized_profit", 0.0),
            "today_closed_realized_loss": pnl_summary.get("today_closed_realized_loss", 0.0),
            "today_closed_realized_pnl": pnl_summary.get("today_closed_realized_pnl", 0.0),
            "today_equity_pnl": okx_pnl["today_equity_pnl"],
            "today_equity_baseline": pnl_summary.get("today_equity_baseline"),
            "today_equity_baseline_total_pnl": pnl_summary.get("today_equity_baseline_total_pnl"),
            "today_equity_baseline_at": pnl_summary.get("today_equity_baseline_at"),
            "today_equity_baseline_source": pnl_summary.get("today_equity_baseline_source"),
            "today_snapshot_date": pnl_summary.get("today_snapshot_date"),
            "today_total_pnl": okx_pnl["today_total_pnl"],
            "today_risk_pnl": pnl_summary.get("today_risk_pnl", 0.0),
            "cumulative_profit": pnl_summary.get("realized_profit", 0.0),
            "cumulative_loss": pnl_summary.get("realized_loss", 0.0),
            "total_pnl": okx_pnl["total_pnl"],
            "cumulative_total_pnl": okx_pnl["cumulative_total_pnl"],
            "total_pnl_pct": okx_pnl["total_pnl_pct"],
            "local_trade_total_pnl": pnl_summary.get("total_pnl", 0.0),
            "local_trade_today_pnl": pnl_summary.get("today_total_pnl", 0.0),
            **_dash._execution_trade_pnl_account_fields(pnl_summary),
            "account_pnl_source": "okx_authoritative" if okx_balance_available else "okx_unavailable",
            "remaining_allocation": okx_available,
            "balance_error": blocking_balance_error,
            "balance_warning": balance_warning,
            "balance_status": okx_snapshot.get("balance_status"),
            "refresh_in_progress": bool(okx_snapshot.get("refresh_in_progress")),
            "balance_source": okx_snapshot.get("balance_source"),
            "okx_available_balance": okx_available,
            "okx_total_balance": okx_snapshot.get("total_balance"),
            "okx_cash_balance": okx_snapshot.get("cash_balance"),
            "okx_equity_balance": okx_snapshot.get("equity_balance"),
            "okx_used_balance": okx_snapshot.get("used_balance"),
            "max_allocatable_balance": okx_allocatable if okx_allocatable is not None else 0.0,
            "allocation_exceeds_balance": False,
            "risk_paused": bool(pause_reason),
            "risk_pause_reason": pause_reason,
            "entry_paused": bool(entry_pause_reason),
            "entry_pause_reason": entry_pause_reason,
            "market_analysis_paused": bool(market_analysis_pause_reason),
            "market_analysis_pause_reason": market_analysis_pause_reason,
        }
    )
    if mode == "paper":
        summary = await _paper_execution_account_summary()
        status.update(
            {
                "paper_execution_available_balance": okx_available,
                "paper_execution_equity": summary.get("equity"),
                "paper_execution_used_margin": position_margin_used,
                "paper_execution_unrealized_pnl": pnl_summary.get("unrealized_pnl"),
                "initial_balance": None,
            }
        )
        return status

    return status


async def _sync_execution_account_to_paper_account() -> None:
    """No-op: OKX-backed paper accounts must not sync fixed local balances."""
    return


async def _sync_models_to_running_services() -> None:
    """Rebuild models from settings.ai_models and sync to running trading service."""
    if not _dash._trading_service or not _dash._trading_service.models:
        return

    import structlog

    log = structlog.get_logger(__name__)

    registry = _dash._trading_service.models
    old_names, new_names = await registry.sync_from_config()
    log.info("models synced from config", old=list(old_names), new=list(new_names))

    # Expert models analyze only; OKX-backed execution balances come from OKX.
    executor = _dash._trading_service.paper_executor
    if executor:
        executor._model_names = [ENSEMBLE_TRADER_NAME]

# ── OKX Settings (split paper / live) ──


# ── Model Server Settings ──


@router.get("/settings/model-server")
async def get_model_server_settings():
    """Return encrypted model-server settings without exposing the password."""
    try:
        payload = await get_model_server_settings_public()
    except ModelServerConfigError as exc:
        raise HTTPException(status_code=503, detail=_model_server_error(exc)) from exc
    return payload.as_dict()


@router.post("/settings/model-server")
async def update_model_server_settings(req: ModelServerSettingsRequest):
    """Save model-server SSH settings for hardware/model monitoring."""
    if not str(req.host or "").strip():
        raise HTTPException(status_code=400, detail="模型服务器地址不能为空")
    if req.port is None:
        raise HTTPException(status_code=400, detail="模型服务器 SSH 端口不能为空")
    if not str(req.username or "").strip():
        raise HTTPException(status_code=400, detail="模型服务器用户名不能为空")

    try:
        payload = await save_model_server_settings(
            host=req.host or "",
            port=req.port,
            username=req.username or "",
            password=req.password,
        )
    except ModelServerConfigNotConfigured as exc:
        raise HTTPException(status_code=400, detail=_model_server_error(exc)) from exc
    except ModelServerConfigError as exc:
        raise HTTPException(status_code=400, detail=_model_server_error(exc)) from exc

    clear_server_monitor_cache()
    return {
        "status": "ok",
        "message": "模型服务器配置已加密保存。",
        "settings": payload.as_dict(),
    }


@router.post("/settings/model-server/test")
async def test_model_server_settings(req: ModelServerSettingsRequest | None = None):
    """Test the saved or submitted model-server settings."""
    try:
        if req and any(
            value is not None for value in (req.host, req.port, req.username, req.password)
        ):
            if (
                not str(req.host or "").strip()
                or req.port is None
                or not str(req.username or "").strip()
            ):
                raise ModelServerConfigNotConfigured("请先填写地址、端口和用户名。")
            info = await build_model_server_info_from_update(
                host=req.host or "",
                port=req.port,
                username=req.username or "",
                password=req.password,
            )
        else:
            info = await load_model_server_info_from_secure_settings()
    except ModelServerConfigNotConfigured as exc:
        raise HTTPException(status_code=400, detail=_model_server_error(exc)) from exc
    except ModelServerConfigError as exc:
        raise HTTPException(status_code=400, detail=_model_server_error(exc)) from exc

    service = ServerMonitorStatusService(info_loader=lambda _root: info)
    result = await asyncio.to_thread(service.collect_sync)
    return {
        "success": bool(result.get("available")),
        "status": result.get("status"),
        "message": result.get("message") or ("连接成功" if result.get("available") else "连接失败"),
        "host": info.host,
        "result": result,
    }


@router.get("/settings/okx")
async def get_okx_settings():
    """Return both paper and live OKX config with secrets masked."""
    paper_creds = settings.get_okx_credentials("paper")
    live_creds = settings.get_okx_credentials("live")
    return {
        "paper": {
            "api_key": mask_secret(paper_creds.get("api_key", "")),
            "has_secret": bool(paper_creds.get("api_secret")),
            "has_passphrase": bool(paper_creds.get("passphrase")),
        },
        "live": {
            "api_key": mask_secret(live_creds.get("api_key", "")),
            "has_secret": bool(live_creds.get("api_secret")),
            "has_passphrase": bool(live_creds.get("passphrase")),
        },
    }


@router.post("/settings/okx")
async def update_okx_settings(req: OKXSettingsRequest):
    """Update OKX credentials for a specific mode (paper or live)."""
    if req.mode not in ("paper", "live"):
        raise HTTPException(status_code=400, detail="mode must be 'paper' or 'live'")

    prefix = "OKX_PAPER" if req.mode == "paper" else "OKX_LIVE"
    updates = {}
    if req.api_key is not None and req.api_key.strip() and not _is_masked_secret(req.api_key):
        updates[f"{prefix}_API_KEY"] = req.api_key.strip()
        await set_runtime_secret(f"okx.{req.mode}.api_key", req.api_key.strip())
        setattr(settings, f"okx_{req.mode}_api_key", req.api_key.strip())
    if (
        req.api_secret is not None
        and req.api_secret.strip()
        and not _is_masked_secret(req.api_secret)
    ):
        updates[f"{prefix}_API_SECRET"] = req.api_secret.strip()
        await set_runtime_secret(f"okx.{req.mode}.api_secret", req.api_secret.strip())
        setattr(settings, f"okx_{req.mode}_api_secret", req.api_secret.strip())
    if req.passphrase is not None and not _is_masked_secret(req.passphrase):
        updates[f"{prefix}_PASSPHRASE"] = req.passphrase.strip()
        if req.passphrase.strip():
            await set_runtime_secret(f"okx.{req.mode}.passphrase", req.passphrase.strip())
        setattr(settings, f"okx_{req.mode}_passphrase", req.passphrase.strip())

    if updates:
        env_updates = strip_secret_env_updates(updates)
        if env_updates:
            settings.update_env_file(env_updates)
        _clear_okx_snapshot_caches(req.mode)

    # Reinitialize connections so displayed OKX balances immediately use the
    # latest credentials. Failures do not block saving the credentials.
    current_mode = settings.trading_mode.value
    if req.mode == current_mode:
        if _dash._data_service:
            try:
                await _dash._data_service.rest_client.reinitialize()
            except Exception as exc:
                logger.warning(
                    "failed to reinitialize data service after OKX credential update",
                    mode=req.mode,
                    error=_connection_error_text(exc),
                )
    if _dash._trading_service:
        from executor.okx_executor import OKXExecutor

        attr = "_okx_live" if req.mode == "live" else "_okx_paper"
        old_executor = getattr(_dash._trading_service, attr, None)
        if old_executor:
            try:
                await old_executor.shutdown()
            except Exception as exc:
                logger.debug(
                    "failed to shutdown previous OKX executor after credential update",
                    mode=req.mode,
                    error=_connection_error_text(exc),
                )
        new_executor = _make_okx_executor(OKXExecutor, req.mode)
        try:
            await new_executor.initialize()
            setattr(_dash._trading_service, attr, new_executor)
        except Exception as exc:
            logger.warning(
                "failed to initialize OKX executor after credential update",
                mode=req.mode,
                error=_connection_error_text(exc),
            )
            setattr(_dash._trading_service, attr, None)

    return {
        "status": "ok",
        "message": f"{req.mode} settings saved.",
        "updated_keys": list(updates.keys()),
    }


@router.post("/settings/okx/test")
async def test_okx_connection(req: OKXTestRequest):
    """Test OKX credentials for paper or live mode by fetching balance."""
    if req.mode not in ("paper", "live"):
        raise HTTPException(status_code=400, detail="mode must be 'paper' or 'live'")

    creds = settings.get_okx_credentials(req.mode)
    if not creds.get("api_key") or not creds.get("api_secret"):
        return {"success": False, "error": "请先配置 API Key 和 API Secret"}
    if not creds.get("passphrase"):
        return {"success": False, "error": "请填写 Passphrase（创建 OKX API Key 时设置的密码短语）"}

    from executor.okx_executor import OKXExecutor

    executor = _make_okx_executor(OKXExecutor, req.mode)
    try:
        await executor.initialize()
        snapshot = await executor.get_balance_snapshot("USDT")
        if snapshot.get("error"):
            error = snapshot.get("error")
            if is_okx_temporary_service_error(error):
                return {
                    "success": False,
                    "error": okx_temporary_service_error_message(error),
                    "error_code": "50001",
                    "retryable": True,
                    "scope": "private_account",
                }
            return {
                "success": False,
                "error": f"连接失败: {_connection_error_text(error)}",
            }
        usdt = float(snapshot.get("free") or 0.0)
        used = float(snapshot.get("used") or 0.0)
        total = float(snapshot.get("total") or 0.0)
        cash = float(snapshot.get("cash") or total or 0.0)
        equity = float(snapshot.get("equity") or total or 0.0)
        allocatable = float(snapshot.get("allocatable") or equity or total or usdt)
        return {
            "success": True,
            "message": (
                f"连接成功 ({req.mode})。USDT 账户余额: {cash:.2f}，"
                f"权益: {equity:.2f}，可交易: {usdt:.2f}，占用: {used:.2f}"
            ),
            "balance_usdt": allocatable,
            "available_balance": usdt,
            "used_balance": used,
            "total_balance": total,
            "cash_balance": cash,
            "equity_balance": equity,
            "allocatable_balance": allocatable,
        }
    except Exception as exc:
        if is_okx_temporary_service_error(exc):
            return {
                "success": False,
                "error": okx_temporary_service_error_message(exc),
                "error_code": "50001",
                "retryable": True,
                "scope": "private_account",
            }
        return {
            "success": False,
            "error": f"连接失败: {_connection_error_text(exc)}",
        }
    finally:
        try:
            await executor.shutdown()
        except Exception as exc:
            logger.debug(
                "OKX executor shutdown failed after connection test",
                mode=req.mode,
                error=_connection_error_text(exc),
            )


@router.get("/settings/okx/balance")
async def get_okx_balances():
    """Fetch USDT balance for both paper and live OKX accounts."""
    result: dict = {"paper": None, "live": None, "paper_error": None, "live_error": None}

    for mode in ("paper", "live"):
        creds = settings.get_okx_credentials(mode)
        if not creds.get("api_key"):
            result[f"{mode}_error"] = "未配置API密钥"
            continue
        snapshot = await _get_okx_usdt_snapshot(mode, force=True)
        if snapshot.get("balance_error"):
            result[f"{mode}_error"] = snapshot.get("balance_error")
        elif snapshot.get("allocatable_balance") is not None:
            result[mode] = snapshot.get("allocatable_balance")
        else:
            result[f"{mode}_error"] = "查询失败"

    return result


@router.get("/settings/execution-account")
async def get_execution_account_settings():
    """Return unified execution-account settings and current balances."""
    paper_status, live_status = await asyncio.gather(
        _execution_account_status("paper"),
        _execution_account_status("live"),
    )
    return {
        "paper": paper_status,
        "live": live_status,
    }


@router.post("/settings/execution-account")
async def update_execution_account_settings(req: ExecutionAccountRequest):
    """Update the execution-account display name."""
    updates: dict[str, str] = {}

    if req.account_name is not None:
        account_name = req.account_name.strip() or "多专家执行账户"
        settings.execution_account_name = account_name
        updates["EXECUTION_ACCOUNT_NAME"] = account_name

    if updates:
        settings.update_env_file(updates)

    paper_status, live_status = await asyncio.gather(
        _execution_account_status("paper"),
        _execution_account_status("live"),
    )

    return {
        "status": "ok",
        "message": "执行账户风控设置已保存；下单资金自动使用 OKX 当前可用余额。",
        "paper": paper_status,
        "live": live_status,
    }


# ── AI Model CRUD ──


@router.get("/settings/ai-models")
async def get_ai_models():
    """Return fixed expert model slots with api_key masked.

    Keep this endpoint lightweight for the settings page; OKX balance checks are
    intentionally handled by /settings/okx/balance and test endpoints.
    """
    models = []
    for m in settings.get_fixed_ai_models(include_empty=True):
        mc = dict(m)
        mc["api_key"] = mask_secret(mc.get("api_key", ""))
        mc["execution_mode"] = "analysis"
        # Fixed expert slots are pinned to the local Qwen carrier. Cloud
        # routing is isolated to the independent high-risk reviewer.
        mc["route_type"] = "local"
        mc["route_label"] = "本地模型服务器"
        mc["route_endpoint"] = "platform loopback:18000/v1"
        mc["provider"] = "BB target inference"
        mc["editable"] = True
        mc["testable"] = True
        models.append(mc)

    execution_accounts = {
        "paper": settings.get_execution_account_config("paper"),
        "live": settings.get_execution_account_config("live"),
    }
    okx_info: dict = {
        "paper_balance": None,
        "paper_error": None,
        "live_balance": None,
        "live_error": None,
        "skipped": True,
    }

    return {
        "models": models,
        "legacy": [],
        "execution_model": ENSEMBLE_TRADER_NAME,
        "execution_account": execution_accounts,
        "okx": okx_info,
    }


@router.post("/settings/ai-models")
async def add_ai_model_fixed(req: AIModelRequest):
    """Fixed expert slots cannot be added from the UI."""
    raise HTTPException(status_code=400, detail="模型槽位已固定，请直接编辑页面中的专家模型。")


@router.put("/settings/ai-models/{name}")
async def update_ai_model_fixed(name: str, req: AIModelRequest):
    """Update one fixed expert model slot."""
    try:
        updates: dict[str, Any] = {}
        if req.api_base is not None:
            updates["api_base"] = _normalize_api_base_or_400(
                req.api_base,
                field_name="AI model API base",
            )
        if req.model is not None:
            updates["model"] = req.model
        if req.api_key is not None and req.api_key.strip() and not _is_masked_secret(req.api_key):
            updates["api_key"] = req.api_key
            await set_runtime_secret(secure_ai_model_key(name), req.api_key.strip())
        updated = settings.set_fixed_ai_model(name, updates)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=safe_error_text(e)) from e

    settings.update_env_file(
        {"AI_MODELS": json.dumps(scrub_ai_model_env(settings.ai_models), ensure_ascii=False)}
    )
    await _sync_models_to_running_services()
    return {"status": "ok", "message": f"Model '{name}' updated.", "model": _masked(updated)}


@router.delete("/settings/ai-models/{name}")
async def delete_ai_model_fixed(name: str):
    """Fixed expert slots cannot be deleted."""
    raise HTTPException(
        status_code=400, detail="固定专家模型不能删除，只能清空 Key 或修改模型配置。"
    )


@router.post("/settings/ai-models/test")
async def test_ai_model_connection(req: AIModelTestRequest):
    """Verify the only permitted fixed-model route without generating a completion."""
    # Fixed roles must use the local Qwen carrier. Cloud providers are isolated
    # to high-risk review and cannot be probed as an alternate decision route.
    api_base = req.api_base
    api_key = req.api_key
    model = req.model

    if req.name and (not api_base or not model):
        for m in settings.get_fixed_ai_models(include_empty=True):
            if m.get("name") == req.name:
                api_base = api_base or m.get("api_base")
                api_key = api_key or m.get("api_key")
                model = model or m.get("model")
                break

    try:
        api_base = normalize_http_base_url(
            api_base,
            field_name="AI model API base",
        )
    except ValueError as exc:
        return {"success": False, "error": _connection_error_text(exc), "model": model}

    if not _is_target_local_model_config(api_base, str(model or ""), str(api_key or "")):
        return {
            "success": False,
            "error": "Fixed roles require qwen3.8-27b on platform loopback 18000",
            "model": model,
        }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(f"{api_base}/models")
        if not response.is_success:
            raise RuntimeError(f"model endpoint returned HTTP {response.status_code}")
        payload = response.json()
        rows = payload.get("data") if isinstance(payload, dict) else []
        model_ids = {
            str(item.get("id") or item.get("root") or "").strip()
            for item in rows
            if isinstance(item, dict)
        }
        if PHASE3_TARGET_MODEL_ID not in model_ids:
            raise RuntimeError("target model identity was not returned by /models")
        return {
            "success": True,
            "message": "Connection OK. Target model identity verified.",
            "model": model,
        }
    except Exception as exc:
        return {"success": False, "error": _connection_error_text(exc), "model": model}


@router.get("/settings/high-risk-review")
async def get_high_risk_review_settings():
    """Return the cloud reviewer identity without exposing its secret."""
    settings.refresh_runtime_env(force=True)
    return _cloud_reviewer_payload()


@router.post("/settings/high-risk-review")
async def update_high_risk_review_settings(req: CloudReviewerSettingsRequest):
    """Atomically save and validate the independent cloud reviewer route."""
    api_base, api_key, model, revision = _cloud_reviewer_candidate(req)
    valid, reason = validate_cloud_reviewer_route(api_base, model, revision, api_key)
    if req.enabled and not valid:
        raise HTTPException(
            status_code=400,
            detail={
                "code": reason,
                "message": "云端 reviewer 配置不完整或不安全，已拒绝保存",
            },
        )
    if any((api_base, model, revision, api_key)) and not valid:
        raise HTTPException(
            status_code=400,
            detail={
                "code": reason,
                "message": "云端 reviewer 配置校验失败，已拒绝保存",
            },
        )

    updates = {
        "HIGH_RISK_REVIEW_ENABLED": "true" if req.enabled else "false",
        "HIGH_RISK_REVIEW_API_BASE": api_base,
        "HIGH_RISK_REVIEW_MODEL": model,
        "HIGH_RISK_REVIEW_MODEL_REVISION": revision,
    }
    settings.high_risk_review_enabled = bool(req.enabled)
    settings.high_risk_review_api_base = api_base
    settings.high_risk_review_model = model
    settings.high_risk_review_model_revision = revision
    if req.api_key is not None and req.api_key.strip() and not _is_masked_secret(req.api_key):
        settings.high_risk_review_api_key = api_key
        await set_runtime_secret("high_risk_review.api_key", api_key)
    env_updates = strip_secret_env_updates(updates)
    if env_updates:
        settings.update_env_file(env_updates)
    _clear_model_training_registry_cache()
    return {"status": "ok", "message": "云端 reviewer 配置已原子保存", **_cloud_reviewer_payload()}


@router.post("/settings/high-risk-review/test")
async def test_high_risk_review_connection(req: CloudReviewerTestRequest):
    """Verify both the configured model identity and a minimal inference call."""
    started = time.perf_counter()
    try:
        api_base, api_key, model, revision = _cloud_reviewer_candidate(req)
    except HTTPException as exc:
        return {"success": False, "status": "invalid_config", "error": str(exc.detail)}
    valid, reason = validate_cloud_reviewer_route(api_base, model, revision, api_key)
    if not valid:
        return {
            "success": False,
            "status": "invalid_config",
            "error": reason,
            "provider": urlsplit(api_base).netloc if api_base else None,
            "model": model,
            "revision": revision,
        }
    headers = cloud_reviewer_auth_headers(api_key)
    try:
        # Use the same bounded read budget as the low-frequency runtime route.
        # A fixed 10-second admin probe produced false negatives for otherwise
        # valid providers while the actual reviewer correctly allowed 30s.
        reviewer_timeout = max(
            10.0,
            min(float(settings.high_risk_review_timeout_seconds or 30.0), 60.0),
        )
        async with httpx.AsyncClient(timeout=reviewer_timeout) as client:
            # Catalogs can be partial. Reserve the dashboard timeout for actual inference.
            model_ids: set[str] = set()
            try:
                models_response = await asyncio.wait_for(
                    client.get(f"{api_base}/models", headers=headers), timeout=3.0
                )
                payload = models_response.json() if models_response.is_success else None
                rows = payload.get("data") if isinstance(payload, dict) else None
                if isinstance(rows, list):
                    model_ids = {
                        str(item.get("id") or item.get("root") or "").strip()
                        for item in rows
                        if isinstance(item, dict)
                    }
                    model_ids.discard("")
            except (TimeoutError, httpx.HTTPError, ValueError):
                # The chat endpoint can still identify the requested model.
                pass

            probe = apply_non_thinking_request_controls(
                model,
                {
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Reply with OK only. This is a connectivity probe.",
                        }
                    ],
                    "temperature": 0,
                    "max_tokens": 16,
                    "stream": False,
                },
            )
            if supports_provider_thinking_disable(model):
                probe = provider_non_thinking_extra_body(probe)
            response = await client.post(
                f"{api_base}/chat/completions", headers=headers, json=probe
            )
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        if not response.is_success:
            return {
                "success": False,
                "status": "chat_probe_http_error",
                "status_code": response.status_code,
                "latency_ms": latency_ms,
                "error": f"cloud reviewer chat probe returned HTTP {response.status_code}",
                "provider": urlsplit(api_base).netloc,
                "model": model,
                "revision": revision,
            }
        completion_payload = response.json()
        choices = completion_payload.get("choices") if isinstance(completion_payload, dict) else []
        choice = choices[0] if isinstance(choices, list) and choices else None
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        returned = completion_payload.get("model") if isinstance(completion_payload, dict) else None
        listed = model in model_ids
        # Keep chat-only compatibility for providers with no catalog. A nonempty
        # catalog omitting the requested ID requires explicit confirmation in chat.
        failure = None
        if not isinstance(content, str) or not content.strip():
            failure = ("invalid_response", "对话接口没有返回有效的回复内容")
        elif returned is not None and (not isinstance(returned, str) or returned.strip() != model):
            failure = ("model_identity_mismatch", "对话接口返回的模型 ID 与配置不一致")
        elif model_ids and not listed and returned is None:
            failure = ("model_identity_missing", "模型列表未列出该模型，且对话响应未返回模型 ID")
        if failure:
            return {
                "success": False,
                "status": failure[0],
                "status_code": response.status_code,
                "latency_ms": latency_ms,
                "error": failure[1],
                "provider": urlsplit(api_base).netloc,
                "model": model,
                "revision": revision,
            }
        identity_source = "models_and_chat_probe" if listed else "chat_probe"
        verification = save_cloud_reviewer_verification(
            api_base=api_base,
            model=model,
            revision=revision,
            api_key=api_key,
            latency_ms=latency_ms,
            provider=urlsplit(api_base).netloc,
            identity_source=identity_source,
        )
        _clear_model_training_registry_cache()
        return {
            "success": True,
            "status": "ready",
            "status_code": response.status_code,
            "latency_ms": latency_ms,
            "provider": urlsplit(api_base).netloc,
            "model": model,
            "revision": revision,
            "effective_revision": revision or "provider-managed",
            "identity_source": identity_source,
            "connection_verified": True,
            "verified_at": verification.get("verified_at"),
            "message": "云端 reviewer 连接成功，模型身份已验证",
        }
    except httpx.TimeoutException:
        return {
            "success": False,
            "status": "timeout",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "error": "cloud reviewer connection timed out",
            "provider": urlsplit(api_base).netloc,
            "model": model,
            "revision": revision,
        }
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        return {
            "success": False,
            "status": "connection_error",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "error": _connection_error_text(exc),
            "provider": urlsplit(api_base).netloc,
            "model": model,
            "revision": revision,
        }


class IntervalRequest(BaseModel):
    interval_seconds: int


class ThresholdsRequest(BaseModel):
    decision_interval: int | None = None
    local_ai_tools_enabled: bool | None = None
    local_ai_tools_api_base: str | None = None
    local_ai_tools_timeout_seconds: float | None = None
    local_ai_tools_circuit_breaker_failures: int | None = None
    local_ai_tools_circuit_breaker_cooldown_seconds: float | None = None
    high_risk_review_enabled: bool | None = None
    high_risk_review_api_base: str | None = None
    high_risk_review_api_key: str | None = None
    high_risk_review_model: str | None = None
    high_risk_review_model_revision: str | None = None
    high_risk_review_timeout_seconds: float | None = None
    high_risk_review_max_tokens: int | None = None
    high_risk_review_circuit_breaker_failures: int | None = None
    high_risk_review_circuit_breaker_cooldown_seconds: float | None = None


def _pct(value: float, digits: int = 2) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def _ratio(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def _threshold_item(
    *,
    key: str,
    label: str,
    current: Any,
    current_display: str | None = None,
    effective: Any | None = None,
    effective_display: str | None = None,
    unit: str = "",
    source: str = "",
    surface: str = "",
    bounds: dict[str, Any] | None = None,
    effect: str,
    increase_effect: str = "",
    decrease_effect: str = "",
    automation: str = "",
    reason: str = "",
    status: str = "active",
) -> dict[str, Any]:
    payload = {
        "key": key,
        "label": label,
        "current": current,
        "current_display": current_display if current_display is not None else str(current),
        "effective": current if effective is None else effective,
        "effective_display": (
            effective_display
            if effective_display is not None
            else (current_display if effective is None else str(effective))
        ),
        "unit": unit,
        "source": source,
        "surface": surface,
        "bounds": bounds or {},
        "effect": effect,
        "increase_effect": increase_effect,
        "decrease_effect": decrease_effect,
        "automation": automation,
        "reason": reason,
        "status": status,
    }
    return payload


def _threshold_catalog() -> dict[str, Any]:
    manual_editable = [
        _threshold_item(
            key="decision_interval_seconds",
            label="决策间隔",
            current=settings.decision_interval_seconds,
            current_display=f"{settings.decision_interval_seconds} 秒",
            unit="seconds",
            source="DECISION_INTERVAL_SECONDS",
            surface="系统设置 - 服务节奏",
            bounds={"min": 10, "max": 3600, "step": 5},
            effect="控制市场分析和持仓复盘的调度频率，不参与交易资格、方向或仓位判断。",
            reason="这是服务资源与响应延迟配置，不是策略收益门槛。",
        ),
    ]
    manual_service_controls = [
        _threshold_item(
            key="local_ai_tools_timeout_seconds",
            label="本地量化工具超时",
            current=settings.local_ai_tools_timeout_seconds,
            unit="seconds",
            source="LOCAL_AI_TOOLS_TIMEOUT_SECONDS",
            surface="系统设置 - 服务连接",
            effect="限制辅助工具调用耗时；超时结果不具备生产影响资格。",
        ),
        _threshold_item(
            key="high_risk_review_timeout_seconds",
            label="外部复核超时",
            current=settings.high_risk_review_timeout_seconds,
            unit="seconds",
            source="HIGH_RISK_REVIEW_TIMEOUT_SECONDS",
            surface="系统设置 - 服务连接",
            effect="限制只读外部复核耗时；复核结果不能授权交易。",
        ),
    ]
    manual_hard_guards = []
    auto_tunable = [
        _threshold_item(
            key="fee_after_return_execution",
            label="费后收益执行资格",
            current="dynamic",
            effective="positive_return_lcb_with_complete_cost_and_provenance",
            source="services.live_ml_profit_contract",
            surface="生产执行",
            effect="只由当前费后收益分布、收益置信下界、实时成本和完整来源决定。",
            automation="缺收益、成本、有效期或来源时 fail-closed。",
        ),
        _threshold_item(
            key="dynamic_position_sizing",
            label="动态仓位",
            current="dynamic",
            effective="continuous_account_risk_budget",
            source="services.entry_profit_risk_sizing",
            surface="生产执行",
            effect="由当前收益质量、计划止损、账户余额和组合风险连续生成。",
        ),
        _threshold_item(
            key="dynamic_leverage",
            label="动态杠杆",
            current="dynamic",
            effective="continuous_return_cost_volatility_exposure_budget",
            source="services.dynamic_leverage_allocator",
            surface="生产执行",
            effect="由收益、成本、波动、敞口和账户风险预算连续生成，并受交易所硬上限约束。",
        ),
        _threshold_item(
            key="dynamic_exit",
            label="动态退出比例",
            current="dynamic",
            effective="fee_after_pnl_stop_continuation_and_exposure",
            source="services.dynamic_exit_policy",
            surface="生产执行",
            effect="由费后持仓收益、计划止损使用率、延续性和组合敞口连续生成。",
        ),
        _threshold_item(
            key="live_execution_cost",
            label="实时执行成本",
            current="dynamic",
            effective="exchange_fee_spread_depth_slippage_funding",
            source="services.execution_cost_model",
            surface="评分与执行",
            effect="逐笔从交易所费率和市场微结构计算；缺失时不回退固定策略成本。",
        ),
    ]
    return {
        "status": "ok",
        "policy": {
            "name": "dynamic_return_policy_governance_v2",
            "hard_risk_auto_relax": False,
            "manual_inputs_require_effect_explanation": True,
            "auto_tunable_not_rendered_as_manual_inputs": True,
            "removed_fake_thresholds": True,
            "strategy_snapshot_version": DEFAULT_TRADING_PARAMS.version,
            "notes": [
                "生产策略不接受人工固定阈值。",
                "账户和交易所硬风险上限不会被系统自动放松。",
                "旧策略字段已从目录和生产调用链删除。",
            ],
        },
        "manual_editable": manual_editable,
        "manual_service_controls": manual_service_controls,
        "manual_hard_guards": manual_hard_guards,
        "auto_tunable": auto_tunable,
        "removed_or_deprecated": [],
        "risk_references": {
            "positive_fee_after_return_lcb": 0.0,
            "profit_factor_unity": 1.0,
        },
    }


@router.get("/settings/thresholds")
async def get_thresholds():
    """Get current decision interval and confidence threshold."""
    settings.refresh_runtime_env(force=True)
    return {
        "decision_interval": settings.decision_interval_seconds,
        "local_ai_tools_enabled": settings.local_ai_tools_enabled,
        "local_ai_tools_api_base": settings.local_ai_tools_api_base,
        "local_ai_tools_timeout_seconds": settings.local_ai_tools_timeout_seconds,
        "local_ai_tools_circuit_breaker_failures": settings.local_ai_tools_circuit_breaker_failures,
        "local_ai_tools_circuit_breaker_cooldown_seconds": settings.local_ai_tools_circuit_breaker_cooldown_seconds,
        "high_risk_review_enabled": settings.high_risk_review_enabled,
        "high_risk_review_api_base": settings.high_risk_review_api_base,
        "high_risk_review_api_key": mask_secret(settings.high_risk_review_api_key),
        "high_risk_review_has_api_key": bool(settings.high_risk_review_api_key),
        "high_risk_review_model": settings.high_risk_review_model,
        "high_risk_review_model_revision": getattr(settings, "high_risk_review_model_revision", ""),
        "high_risk_review_timeout_seconds": settings.high_risk_review_timeout_seconds,
        "high_risk_review_max_tokens": settings.high_risk_review_max_tokens,
        "high_risk_review_token_floor": HIGH_RISK_REVIEW_TOKEN_FLOOR,
        "high_risk_review_token_cap": HIGH_RISK_REVIEW_TOKEN_CAP,
        "high_risk_review_circuit_breaker_failures": settings.high_risk_review_circuit_breaker_failures,
        "high_risk_review_circuit_breaker_cooldown_seconds": settings.high_risk_review_circuit_breaker_cooldown_seconds,
    }


@router.get("/settings/threshold-catalog")
async def get_threshold_catalog():
    """Return threshold governance with automation and manual-change impact notes."""
    settings.refresh_runtime_env(force=True)
    return _threshold_catalog()


@router.post("/settings/thresholds")
async def update_thresholds(req: ThresholdsRequest):
    """Update service cadence and account/exchange hard limits."""
    updates = {}

    if req.decision_interval is not None:
        if req.decision_interval < 10:
            raise HTTPException(status_code=400, detail="Interval must be at least 10 seconds")
        if req.decision_interval > 3600:
            raise HTTPException(status_code=400, detail="Interval must be at most 3600 seconds")
        settings.decision_interval_seconds = req.decision_interval
        updates["DECISION_INTERVAL_SECONDS"] = str(req.decision_interval)

    if req.local_ai_tools_enabled is not None:
        settings.local_ai_tools_enabled = bool(req.local_ai_tools_enabled)
        updates["LOCAL_AI_TOOLS_ENABLED"] = "true" if settings.local_ai_tools_enabled else "false"

    if req.local_ai_tools_api_base is not None:
        settings.local_ai_tools_api_base = _normalize_api_base_or_400(
            req.local_ai_tools_api_base,
            field_name="Local AI tools API base",
        )
        updates["LOCAL_AI_TOOLS_API_BASE"] = settings.local_ai_tools_api_base

    if req.local_ai_tools_timeout_seconds is not None:
        if req.local_ai_tools_timeout_seconds < 0.2 or req.local_ai_tools_timeout_seconds > 15:
            raise HTTPException(
                status_code=400, detail="Local AI tools timeout must be between 0.2 and 15 seconds"
            )
        settings.local_ai_tools_timeout_seconds = float(req.local_ai_tools_timeout_seconds)
        updates["LOCAL_AI_TOOLS_TIMEOUT_SECONDS"] = str(settings.local_ai_tools_timeout_seconds)

    if req.local_ai_tools_circuit_breaker_failures is not None:
        if (
            req.local_ai_tools_circuit_breaker_failures < 1
            or req.local_ai_tools_circuit_breaker_failures > 20
        ):
            raise HTTPException(
                status_code=400,
                detail="Local AI tools circuit breaker failures must be between 1 and 20",
            )
        settings.local_ai_tools_circuit_breaker_failures = int(
            req.local_ai_tools_circuit_breaker_failures
        )
        updates["LOCAL_AI_TOOLS_CIRCUIT_BREAKER_FAILURES"] = str(
            settings.local_ai_tools_circuit_breaker_failures
        )

    if req.local_ai_tools_circuit_breaker_cooldown_seconds is not None:
        cooldown = float(req.local_ai_tools_circuit_breaker_cooldown_seconds)
        if cooldown < 5 or cooldown > 3600:
            raise HTTPException(
                status_code=400,
                detail="Local AI tools circuit breaker cooldown must be between 5 and 3600 seconds",
            )
        settings.local_ai_tools_circuit_breaker_cooldown_seconds = cooldown
        updates["LOCAL_AI_TOOLS_CIRCUIT_BREAKER_COOLDOWN_SECONDS"] = str(cooldown)

    if req.high_risk_review_enabled is not None:
        settings.high_risk_review_enabled = bool(req.high_risk_review_enabled)
        updates["HIGH_RISK_REVIEW_ENABLED"] = (
            "true" if settings.high_risk_review_enabled else "false"
        )

    if req.high_risk_review_api_base is not None:
        settings.high_risk_review_api_base = _normalize_api_base_or_400(
            req.high_risk_review_api_base,
            field_name="High-risk review API base",
        )
        updates["HIGH_RISK_REVIEW_API_BASE"] = settings.high_risk_review_api_base

    if req.high_risk_review_api_key is not None:
        api_key = req.high_risk_review_api_key.strip()
        if api_key and not _is_masked_secret(api_key):
            settings.high_risk_review_api_key = api_key
            updates["HIGH_RISK_REVIEW_API_KEY"] = settings.high_risk_review_api_key
            await set_runtime_secret("high_risk_review.api_key", api_key)

    if req.high_risk_review_model is not None:
        settings.high_risk_review_model = req.high_risk_review_model.strip()
        updates["HIGH_RISK_REVIEW_MODEL"] = settings.high_risk_review_model

    if req.high_risk_review_model_revision is not None:
        settings.high_risk_review_model_revision = req.high_risk_review_model_revision.strip()
        updates["HIGH_RISK_REVIEW_MODEL_REVISION"] = settings.high_risk_review_model_revision

    if req.high_risk_review_timeout_seconds is not None:
        timeout_seconds = float(req.high_risk_review_timeout_seconds)
        if timeout_seconds < 5 or timeout_seconds > 120:
            raise HTTPException(
                status_code=400,
                detail="High-risk review timeout must be between 5 and 120 seconds",
            )
        settings.high_risk_review_timeout_seconds = timeout_seconds
        updates["HIGH_RISK_REVIEW_TIMEOUT_SECONDS"] = str(timeout_seconds)

    if req.high_risk_review_max_tokens is not None:
        max_tokens = int(req.high_risk_review_max_tokens)
        if max_tokens < HIGH_RISK_REVIEW_TOKEN_FLOOR or max_tokens > HIGH_RISK_REVIEW_TOKEN_CAP:
            raise HTTPException(
                status_code=400,
                detail=(
                    "High-risk review max tokens must be between "
                    f"{HIGH_RISK_REVIEW_TOKEN_FLOOR} and {HIGH_RISK_REVIEW_TOKEN_CAP}"
                ),
            )
        settings.high_risk_review_max_tokens = max_tokens
        updates["HIGH_RISK_REVIEW_MAX_TOKENS"] = str(max_tokens)

    if req.high_risk_review_circuit_breaker_failures is not None:
        failures = int(req.high_risk_review_circuit_breaker_failures)
        if failures < 1 or failures > 20:
            raise HTTPException(
                status_code=400,
                detail="High-risk review circuit breaker failures must be between 1 and 20",
            )
        settings.high_risk_review_circuit_breaker_failures = failures
        updates["HIGH_RISK_REVIEW_CIRCUIT_BREAKER_FAILURES"] = str(failures)

    if req.high_risk_review_circuit_breaker_cooldown_seconds is not None:
        cooldown = float(req.high_risk_review_circuit_breaker_cooldown_seconds)
        if cooldown < 5 or cooldown > 3600:
            raise HTTPException(
                status_code=400,
                detail="High-risk review circuit breaker cooldown must be between 5 and 3600 seconds",
            )
        settings.high_risk_review_circuit_breaker_cooldown_seconds = cooldown
        updates["HIGH_RISK_REVIEW_CIRCUIT_BREAKER_COOLDOWN_SECONDS"] = str(cooldown)

    if updates:
        env_updates = strip_secret_env_updates(updates)
        if env_updates:
            settings.update_env_file(env_updates)

    return {
        "status": "ok",
        "message": "Settings updated.",
        "decision_interval": settings.decision_interval_seconds,
        "local_ai_tools_enabled": settings.local_ai_tools_enabled,
        "local_ai_tools_api_base": settings.local_ai_tools_api_base,
        "local_ai_tools_timeout_seconds": settings.local_ai_tools_timeout_seconds,
        "local_ai_tools_circuit_breaker_failures": settings.local_ai_tools_circuit_breaker_failures,
        "local_ai_tools_circuit_breaker_cooldown_seconds": settings.local_ai_tools_circuit_breaker_cooldown_seconds,
        "high_risk_review_enabled": settings.high_risk_review_enabled,
        "high_risk_review_api_base": settings.high_risk_review_api_base,
        "high_risk_review_api_key": mask_secret(settings.high_risk_review_api_key),
        "high_risk_review_has_api_key": bool(settings.high_risk_review_api_key),
        "high_risk_review_model": settings.high_risk_review_model,
        "high_risk_review_model_revision": getattr(settings, "high_risk_review_model_revision", ""),
        "high_risk_review_timeout_seconds": settings.high_risk_review_timeout_seconds,
        "high_risk_review_max_tokens": settings.high_risk_review_max_tokens,
        "high_risk_review_token_floor": HIGH_RISK_REVIEW_TOKEN_FLOOR,
        "high_risk_review_token_cap": HIGH_RISK_REVIEW_TOKEN_CAP,
        "high_risk_review_circuit_breaker_failures": settings.high_risk_review_circuit_breaker_failures,
        "high_risk_review_circuit_breaker_cooldown_seconds": settings.high_risk_review_circuit_breaker_cooldown_seconds,
    }


@router.post("/settings/interval")
async def update_decision_interval(req: IntervalRequest):
    """Update the decision interval dynamically (no restart needed)."""
    if req.interval_seconds < 10:
        raise HTTPException(status_code=400, detail="Interval must be at least 10 seconds")
    if req.interval_seconds > 3600:
        raise HTTPException(status_code=400, detail="Interval must be at most 3600 seconds")

    settings.decision_interval_seconds = req.interval_seconds
    settings.update_env_file({"DECISION_INTERVAL_SECONDS": str(req.interval_seconds)})

    return {
        "status": "ok",
        "message": f"Decision interval updated to {req.interval_seconds}s",
        "decision_interval": req.interval_seconds,
    }
