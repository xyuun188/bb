"""
Central configuration using pydantic-settings.
All modules import settings from here. Single source of truth.
"""

from __future__ import annotations

import json
import os
import re
import time
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse

from dotenv import dotenv_values
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from core.model_topology import TARGET_SINGLE_MODEL_ID
from core.secret_utils import is_masked_secret, is_sensitive_key, redact_mapping

ENSEMBLE_TRADER_NAME = "ensemble_trader"
DECISION_MAKER_NAME = "decision_maker"
TARGET_LOCAL_AI_API_BASE = "http://127.0.0.1:18000/v1"
ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
ENV_SIMPLE_VALUE_RE = re.compile(r"^[A-Za-z0-9_./:@,+-]*$")
RUNTIME_ENV_REFRESH_MIN_SECONDS = 2.0


def _is_target_local_model_config(api_base: str, model: str, api_key: str = "") -> bool:
    """Validate the only permitted fixed trading-model route.

    Fixed expert and final-decision roles share the same local carrier. Cloud
    models belong exclusively to the separately configured high-risk reviewer;
    accepting them here would silently recreate an unsupported multi-model
    routing topology.
    """

    if str(api_key or "").strip() or str(model or "").strip().lower() != TARGET_SINGLE_MODEL_ID:
        return False
    try:
        parsed = urlparse(str(api_base or "").strip())
    except ValueError:
        return False
    return bool(
        parsed.scheme in {"http", "https"}
        and str(parsed.hostname or "").lower() in {"127.0.0.1", "localhost", "::1"}
        and parsed.port == 18000
        and parsed.path.rstrip("/") == "/v1"
    )

FIXED_AI_MODEL_SLOTS: list[dict[str, Any]] = [
    {
        "name": "trend_expert",
        "label": "行情方向专家",
        "role": "trend_direction",
        "description": "只判断当前币种短线方向：做多、做空、震荡或不确定；不负责仓位和风控。",
        "weight": 0.18,
    },
    {
        "name": "momentum_expert",
        "label": "盈利质量专家",
        "role": "profit_quality",
        "description": "判断这笔交易值不值得做：预期净收益、亏损概率、盈亏比、手续费覆盖和小赚大亏风险。",
        "weight": 0.30,
    },
    {
        "name": "sentiment_expert",
        "label": "短线时序专家",
        "role": "short_timeseries",
        "description": "判断未来 1/5/10/30 分钟方向、动量延续、回撤风险、假突破和事件/情绪冲击。",
        "weight": 0.20,
    },
    {
        "name": "position_expert",
        "label": "持仓退出专家",
        "role": "position_exit",
        "description": "只看已有仓位：浮盈落袋、亏损修复、加仓、减仓、全平和资金轮转。",
        "weight": 0.20,
    },
    {
        "name": "risk_expert",
        "label": "异常风控专家",
        "role": "risk_anomaly",
        "description": "只负责异常插针、流动性、极端波动、保证金、交易所限制和硬风险拦截。",
        "weight": 0.12,
    },
    {
        "name": DECISION_MAKER_NAME,
        "label": "最终交易员",
        "role": "final_decision",
        "description": "读取专家、交叉验证、本地模型和风控证据后，只做最终交易动作确认或否决。",
        "weight": 0.0,
    },
]

POSITION_ANALYSIS_EXPERT_NAMES: tuple[str, ...] = tuple(
    str(slot["name"])
    for slot in FIXED_AI_MODEL_SLOTS
    if slot.get("name") != DECISION_MAKER_NAME
)
MARKET_ANALYSIS_EXPERT_NAMES: tuple[str, ...] = tuple(
    str(slot["name"])
    for slot in FIXED_AI_MODEL_SLOTS
    if slot.get("name") != DECISION_MAKER_NAME and slot.get("role") != "position_exit"
)

# Cloud calls are deliberately limited to low-frequency review work.  The
# realtime expert slots never use these routes; the catalog is exposed to the
# dashboard so operators can see exactly which work is local versus optional
# cloud review.
CLOUD_LOW_FREQUENCY_ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {
        "id": "high_risk_review",
        "label": "高风险开仓复核",
        "frequency": "低频",
        "route": "cloud",
        "status": "独立云端路由（配置并通过测试后启用）",
    },
    {
        "id": "deep_consultation",
        "label": "重大分歧深度会诊",
        "frequency": "低频",
        "route": "local_fallback",
        "status": "当前走本地 Qwen3.8-27B；云端 reviewer 配置后可作为后续扩展",
    },
    {
        "id": "news_event_review",
        "label": "新闻/事件复核",
        "frequency": "低频",
        "route": "collector_only",
        "status": "只写入情绪与训练样本，不直接参与下单",
    },
)


class TradingMode(StrEnum):
    PAPER = "paper"
    LIVE = "live"


def _format_env_value(value: str) -> str:
    """Format one-line dotenv values without changing simple existing output."""
    if value == "" or ENV_SIMPLE_VALUE_RE.fullmatch(value):
        return value
    return json.dumps(value, ensure_ascii=False)


def _parse_json_env_value(value: Any) -> Any:
    """Parse structured environment values strictly as JSON."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def parse_external_event_scraper_sources_value(v: Any) -> list[dict[str, Any]]:
    if isinstance(v, str):
        text = v.strip()
        if not text:
            return []
        parsed = _parse_json_env_value(text) if text.startswith(("[", "{")) else None
        if parsed is not None:
            return parse_external_event_scraper_sources_value(parsed)
        return [{"url": item.strip()} for item in text.split(",") if item.strip()]
    if isinstance(v, dict):
        return [dict(v)]
    if isinstance(v, list):
        sources: list[dict[str, Any]] = []
        for item in v:
            if isinstance(item, dict):
                sources.append(dict(item))
            elif str(item or "").strip():
                sources.append({"url": str(item).strip()})
        return sources
    return []


_OKX_PLACEHOLDER_SECRET_VALUES = {
    "1",
    "0",
    "test",
    "demo",
    "placeholder",
    "changeme",
    "change-me",
    "replace-me",
    "todo",
    "none",
    "null",
}


def _normalise_okx_secret(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if is_masked_secret(text):
        return ""
    lowered = text.lower()
    if lowered in _OKX_PLACEHOLDER_SECRET_VALUES:
        return ""
    if len(text) == 1:
        return ""
    return text


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- OKX Exchange (separate credentials for paper/demo vs live/real) ---
    # Paper trading (OKX demo/sandbox)
    okx_paper_api_key: str = ""
    okx_paper_api_secret: str = ""
    okx_paper_passphrase: str = ""
    # Live trading (OKX real exchange)
    okx_live_api_key: str = ""
    okx_live_api_secret: str = ""
    okx_live_passphrase: str = ""
    okx_proxy: str = ""
    # Entry execution policy. Post-only entries rest at the touch; when the
    # wait expires the unfilled remainder falls back to a market order so a
    # passive miss can never strand an unprotected position or silently drop
    # the entry. This only changes the entry fee leg; the decision gate is
    # untouched and stays fail-closed.
    # Directions that must not open new entries, comma separated from
    # {"long", "short"}. Empty keeps both directions live. Measured negative
    # fee-after expectancy can add a side, but a side pinned here is never
    # unblocked by a favourable sample.
    blocked_entry_sides: str = ""
    okx_entry_post_only_enabled: bool = True
    # Bound the passive wait: long enough to catch a touch fill, short enough
    # that a miss cannot materially delay the entry.
    okx_entry_post_only_timeout_seconds: float = 4.0
    okx_entry_post_only_poll_seconds: float = 0.5
    # Measured share of post-only entries that fill before the wait expires.
    # The cost model credits maker fees only by this rate, so a zero prior
    # keeps every estimate on the conservative taker basis.
    okx_entry_post_only_fill_probability: float = 0.35

    # --- AI API (OpenAI-compatible) ---
    # Per-model AI configurations (list of dicts from AI_MODELS env var)
    # Each element: {"name": "gpt-5.4", "api_base": "...", "api_key": "...", "model": "...", "balance": 1000}
    ai_models: Annotated[list[dict], NoDecode] = Field(default_factory=list)
    local_ai_tools_enabled: bool = False
    local_ai_tools_api_base: str = ""
    local_ai_tools_api_key: str = ""
    local_ai_tools_timeout_seconds: float = 15.0
    local_ai_tools_circuit_breaker_failures: int = 3
    local_ai_tools_circuit_breaker_cooldown_seconds: float = 45.0
    # Deployment profile is explicit so monitors and sync scripts cannot drift
    # into incompatible tunnel contracts.
    model_topology_profile: str = Field(
        default="target_single_model", validation_alias="BB_MODEL_TOPOLOGY_PROFILE"
    )
    high_risk_review_enabled: bool = True
    high_risk_review_api_base: str = ""
    high_risk_review_api_key: str = ""
    # Cloud reviewer identity must be supplied explicitly by the deployment;
    # no provider-specific model is a safe default.
    high_risk_review_model: str = ""
    high_risk_review_model_revision: str = ""
    high_risk_review_timeout_seconds: float = 30.0
    high_risk_review_max_tokens: int = 480
    high_risk_review_circuit_breaker_failures: int = 2
    high_risk_review_circuit_breaker_cooldown_seconds: float = 120.0
    high_risk_review_disagreement_threshold: float = 1 / 3
    high_risk_review_tail_risk_threshold: float = 0.65
    high_risk_review_leverage_threshold: float = 8.0
    high_risk_review_position_size_threshold: float = 0.12
    high_risk_review_min_confidence: float = 0.5

    # --- Database ---
    database_url: str = "sqlite+aiosqlite:///./data/trading.db"
    database_pool_size: int = 16
    database_max_overflow: int = 24
    database_pool_timeout_seconds: float = 5.0
    # Keep a cooperative ceiling below the raw SQLAlchemy pool capacity so
    # background sync, training, dashboard reads, and market analysis cannot
    # all consume overflow connections at once.
    database_session_concurrency: int = 24

    # --- Redis ---
    redis_url: str = "redis://localhost:6379/0"
    use_fakeredis: bool = True

    # --- Trading Parameters ---
    trading_mode: TradingMode = TradingMode.PAPER
    symbols: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    )
    initial_virtual_balance: float = 100_000.0
    model_initial_balances: Annotated[dict[str, float], NoDecode] = Field(default_factory=dict)
    execution_account_name: str = "多专家执行账户"
    execution_account_balances: Annotated[dict[str, float], NoDecode] = Field(default_factory=dict)
    live_rules_canary_enabled: bool = True
    live_rules_canary_max_notional_usdt: float = 10.0
    live_rules_canary_max_open_positions: int = 1
    live_rules_canary_max_daily_loss_usdt: float = 3.0
    decision_interval_seconds: int = 60
    auto_scan_symbol_limit: int = 20
    market_analysis_watchdog_seconds: int = 180
    position_analysis_watchdog_seconds: int = 180
    cny_per_usdt_assumption: float = 7.2
    expert_memory_enabled: bool = True
    # The verified Qwen3.8-27B carrier has one worker. Extra client-side
    # concurrency only creates a queue and makes a fast request look slow.
    ai_llm_concurrency: int = 1
    # Bound provider calls per symbol analysis so repair/fallback/consultation
    # cannot turn one local-model round into a multi-minute queue.
    # Generic callers keep the historical two-call budget; the model registry
    # clamps target Qwen3.8-27B analyses to one call when it detects the
    # single-worker production carrier.
    ai_llm_max_calls_per_analysis: int = 2
    ai_llm_call_delay_seconds: float = 0.0
    ai_expert_timeout_seconds: float = 15.0
    ai_decision_maker_timeout_seconds: float = 12.0
    ai_expert_max_completion_tokens: int = 360
    # Fast independent experts need enough room to finish their JSON contract.
    ai_fast_expert_max_completion_tokens: int = 700
    ai_decision_maker_max_completion_tokens: int = 320
    ai_batch_experts_enabled: bool = True
    ai_batch_expert_max_completion_tokens: int = 560
    # The fixed Qwen carrier has a bounded queue wait plus generation window.
    # Keep the batch caller budget large enough to cover both phases.
    ai_batch_expert_timeout_seconds: float = 26.0
    # The local Qwen3.8-27B carrier is deliberately stricter than generic
    # batch providers.  Keep this contract separate: cloud reviewers can use
    # their own longer low-frequency budget without allowing the single A100
    # hot path to regress to a 35-second request.
    ai_target_qwen_max_completion_tokens: int = 96
    # The target queue budget is part of the Phase 3 model contract.
    ai_target_qwen_timeout_seconds: float = 26.0
    # A malformed compact response must not suppress every following symbol
    # for the generic 180-second format-failure window.  Keep a short retry
    # cooldown for the single-worker carrier while preserving fail-closed
    # analysis for the affected symbol.
    ai_target_qwen_format_failure_circuit_breaker_seconds: float = 3.0
    ai_batch_expert_circuit_breaker_seconds: float = 0.0
    ai_batch_expert_transient_circuit_breaker_seconds: float = 3.0
    ai_batch_expert_format_failure_circuit_breaker_seconds: float = 180.0
    strategy_learning_llm_candidates_enabled: bool = True
    strategy_learning_llm_candidate_interval_seconds: int = 21600
    strategy_learning_llm_candidate_timeout_seconds: float = 20.0
    strategy_learning_llm_candidate_max_tokens: int = 360
    sentiment_blocking_timeout_seconds: float = 6.0
    cryptopanic_api_key: str = ""
    coinmarketcal_api_key: str = ""
    newsapi_api_key: str = ""
    external_event_scraper_enabled: bool = False
    # Optional collector-only switch; keep the trading hot path isolated.
    external_event_scraper_trading_process_enabled: bool = False
    external_event_scraper_sources: Annotated[list[dict[str, Any]], NoDecode] = Field(
        default_factory=list
    )
    external_event_scraper_interval_seconds: int = 900
    external_event_scraper_timeout_seconds: float = 6.0
    external_event_scraper_max_sources: int = 6
    external_event_scraper_max_items_per_source: int = 8
    vector_memory_enabled: bool = False
    vector_memory_backend: str = "jsonl"
    vector_memory_dimension: int = 96
    vector_memory_max_documents: int = 20000
    vector_memory_decision_index_limit: int = 1200
    vector_memory_news_index_limit: int = 1500
    vector_memory_auto_reindex_enabled: bool = True
    vector_memory_auto_reindex_interval_seconds: int = 1800
    vector_memory_operation_timeout_seconds: float = 2.0

    # --- Risk Management ---

    # --- Web Dashboard ---
    dashboard_port: int = 8002
    dashboard_host: str = "127.0.0.1"
    dashboard_cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    dashboard_admin_api_key: str = ""
    dashboard_inline_enabled: bool = True
    dashboard_auth_enabled: bool = False
    dashboard_auth_username: str = ""
    dashboard_auth_password_hash: str = ""
    dashboard_auth_email: str = ""
    dashboard_session_secret: str = ""
    dashboard_session_ttl_seconds: int = 43200
    dashboard_auth_cookie_secure: bool = False
    system_audit_history_enabled: bool = True
    system_audit_history_interval_seconds: int = 300
    system_audit_history_max_records: int = 500
    data_collection_status_refresh_interval_seconds: int = 300

    # --- Notifications ---

    # --- Logging ---
    log_level: str = "INFO"
    log_file: str = "./data/trading.log"
    log_max_bytes: int = 200 * 1024 * 1024
    log_backup_count: int = 5

    # --- Derived paths ---
    _runtime_env_last_mtime: float = 0.0
    _runtime_env_last_checked: float = 0.0

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent

    @property
    def data_dir(self) -> Path:
        p = self.project_root / "data"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def is_paper_trading(self) -> bool:
        return self.trading_mode == TradingMode.PAPER

    @property
    def is_live_trading(self) -> bool:
        return self.trading_mode == TradingMode.LIVE

    def get_okx_credentials(self, mode: str | None = None) -> dict[str, str]:
        """Return OKX credentials for the given mode ("paper" or "live").

        Paper and live credentials are isolated and must be configured explicitly.
        """
        m = mode or self.trading_mode.value
        if m == "paper":
            key = self.okx_paper_api_key
            secret = self.okx_paper_api_secret
            passphrase = self.okx_paper_passphrase
        else:  # live
            key = self.okx_live_api_key
            secret = self.okx_live_api_secret
            passphrase = self.okx_live_passphrase
        key = _normalise_okx_secret(key)
        secret = _normalise_okx_secret(secret)
        passphrase = _normalise_okx_secret(passphrase)
        result = {"api_key": key, "api_secret": secret}
        if passphrase:
            result["passphrase"] = passphrase
        return result

    def is_okx_demo(self, mode: str | None = None) -> bool:
        """Paper mode always uses demo/sandbox; live always uses real."""
        m = mode or self.trading_mode.value
        return m == "paper"

    @field_validator("symbols", mode="before")
    @classmethod
    def parse_symbols(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            parsed = _parse_json_env_value(v)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [s.strip() for s in v.split(",") if s.strip()]
        if isinstance(v, list):
            return [str(item).strip() for item in v if str(item).strip()]
        return []

    @field_validator("dashboard_cors_origins", mode="before")
    @classmethod
    def parse_dashboard_cors_origins(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            if not v.strip():
                return []
            parsed = _parse_json_env_value(v)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [item.strip() for item in v.split(",") if item.strip()]
        if isinstance(v, list):
            return [str(item).strip() for item in v if str(item).strip()]
        return []

    @field_validator("external_event_scraper_sources", mode="before")
    @classmethod
    def parse_external_event_scraper_sources(cls, v: Any) -> list[dict[str, Any]]:
        return parse_external_event_scraper_sources_value(v)

    def dashboard_allowed_origins(self) -> list[str]:
        """Return explicit Dashboard CORS origins without wildcard credentials."""
        if self.dashboard_cors_origins:
            return list(dict.fromkeys(self.dashboard_cors_origins))
        port = int(self.dashboard_port or 8002)
        host = str(self.dashboard_host or "127.0.0.1").strip()
        origins = [f"http://127.0.0.1:{port}", f"http://localhost:{port}"]
        wildcard_hosts = {"0.0.0.0", "::"}  # noqa: S104 - rejected, not bound.
        if host and host not in {"127.0.0.1", "localhost"} and host not in wildcard_hosts:
            origins.append(f"http://{host}:{port}")
        return list(dict.fromkeys(origins))

    @field_validator("model_initial_balances", mode="before")
    @classmethod
    def parse_model_balances(cls, v: Any) -> dict[str, float]:
        if isinstance(v, str):
            parsed = _parse_json_env_value(v)
            if isinstance(parsed, dict):
                return {str(k): float(val) for k, val in parsed.items() if val is not None}
            return {}
        if isinstance(v, dict):
            return {str(k): float(val) for k, val in v.items() if val is not None}
        return {}

    @field_validator(
        "execution_account_balances",
        mode="before",
    )
    @classmethod
    def parse_execution_account_maps(cls, v: Any) -> dict[str, float]:
        if isinstance(v, str):
            parsed = _parse_json_env_value(v)
            if not isinstance(parsed, dict):
                return {}
            return {str(k): float(val) for k, val in parsed.items() if val is not None}
        if isinstance(v, dict):
            return {str(k): float(val) for k, val in v.items() if val is not None}
        return {}

    @field_validator("ai_models", mode="before")
    @classmethod
    def parse_ai_models(cls, v: Any) -> list[dict]:
        if isinstance(v, str):
            if not v.strip():
                return []
            parsed = _parse_json_env_value(v)
            if isinstance(parsed, dict):
                return [parsed]
            if isinstance(parsed, list):
                return [dict(item) for item in parsed if isinstance(item, dict)]
            return []
        if isinstance(v, dict):
            return [v]
        if isinstance(v, list):
            return [dict(item) for item in v if isinstance(item, dict)]
        return []

    def get_fixed_ai_models(self, include_empty: bool = True) -> list[dict[str, Any]]:
        """Return every fixed trading role on the canonical local Qwen route.

        Fixed roles are deployment topology, not provider slots.  They must not
        disappear just because ``AI_MODELS`` is absent from one runtime process.
        """
        configured_by_name = {
            str(m.get("name", "")): dict(m)
            for m in self.ai_models
            if isinstance(m, dict) and m.get("name")
        }
        result: list[dict[str, Any]] = []
        # An empty AI_MODELS value means the canonical target topology should
        # still be advertised for every fixed role. Once any explicit rows are
        # present, include_empty=False becomes a true configured-row filter.
        implicit_topology = not configured_by_name
        for slot in FIXED_AI_MODEL_SLOTS:
            cfg = dict(configured_by_name.get(slot["name"], {}))
            has_cfg = bool(cfg) or implicit_topology
            merged = {
                **slot,
                # Keep an unconfigured slot visible in the admin catalog, but
                # do not claim it is configured until its route is explicitly
                # persisted. Explicit values are preserved so invalid remote
                # routes are diagnosable instead of being silently replaced.
                "api_base": str(cfg.get("api_base") or TARGET_LOCAL_AI_API_BASE),
                "api_key": str(cfg.get("api_key") or ""),
                "model": str(cfg.get("model") or TARGET_SINGLE_MODEL_ID),
                "enabled": bool(cfg.get("enabled", True)),
            }
            if "balance" in cfg:
                merged["balance"] = cfg["balance"]
            api_base = str(merged.get("api_base") or "")
            model = str(merged.get("model") or "")
            api_key = str(merged.get("api_key") or "")
            configured = has_cfg and _is_target_local_model_config(api_base, model, api_key)
            merged["configured"] = configured
            merged["configuration_type"] = (
                "target_local" if configured else "invalid_target_local" if has_cfg else "unconfigured"
            )
            if include_empty or configured:
                result.append(merged)
        return result

    def set_fixed_ai_model(self, name: str, updates: dict[str, Any]) -> dict[str, Any]:
        """Update one fixed expert slot and persist it in settings.ai_models."""
        slots_by_name = {slot["name"]: slot for slot in FIXED_AI_MODEL_SLOTS}
        if name not in slots_by_name:
            raise ValueError(f"Unknown fixed AI model slot: {name}")

        current = {m.get("name"): dict(m) for m in self.ai_models if isinstance(m, dict)}
        existing = current.get(name, {})
        slot = slots_by_name[name]
        updated = {
            **existing,
            "name": name,
            "role": slot["role"],
            "label": slot["label"],
            "weight": slot["weight"],
            "api_base": TARGET_LOCAL_AI_API_BASE,
            "api_key": "",
            "model": TARGET_SINGLE_MODEL_ID,
            "enabled": bool(updates.get("enabled", existing.get("enabled", True))),
        }
        requested_api_base = str(updates.get("api_base") or TARGET_LOCAL_AI_API_BASE).strip()
        requested_model = str(updates.get("model") or TARGET_SINGLE_MODEL_ID).strip()
        requested_api_key = str(updates.get("api_key") or "").strip()
        if not _is_target_local_model_config(
            requested_api_base,
            requested_model,
            requested_api_key,
        ):
            raise ValueError("fixed roles require qwen3.8-27b on platform loopback 18000")
        current[name] = updated

        ordered = []
        for fixed in FIXED_AI_MODEL_SLOTS:
            cfg = current.get(fixed["name"])
            if cfg:
                ordered.append(cfg)
        self.ai_models = ordered
        return updated

    def get_initial_balance(self, model_name: str) -> float:
        """Return initial balance for a specific model.

        Looks up model_initial_balances dict first, falls back to global default.
        """
        return self.model_initial_balances.get(model_name, self.initial_virtual_balance)

    def get_execution_account_config(self, mode: str = "paper") -> dict[str, Any]:
        """Return the mode-specific execution account quota and risk settings."""
        mode = "live" if mode == "live" else "paper"
        return {
            "mode": mode,
            "account_name": self.execution_account_name,
            "internal_model_name": ENSEMBLE_TRADER_NAME,
            "allocated_balance": None,
        }

    def to_safe_dict(self) -> dict[str, Any]:
        """Export settings with secrets masked, for logging/debugging."""
        return redact_mapping(self.model_dump())

    def update_env_file(self, updates: dict[str, Any]) -> None:
        """Write key=value updates to the .env file, preserving existing lines."""
        env_path = self.project_root / ".env"

        updates_str: dict[str, str] = {}
        for raw_key, raw_value in updates.items():
            key = str(raw_key or "").strip()
            if raw_value is None:
                value = ""
            elif isinstance(raw_value, (dict, list, tuple)):
                value = json.dumps(raw_value, ensure_ascii=False)
            else:
                value = str(raw_value)
            if not ENV_KEY_RE.fullmatch(key):
                raise ValueError(f"Invalid .env key: {key!r}")
            if "\n" in value or "\r" in value:
                raise ValueError(f"Invalid newline in .env value for {key}")
            if is_sensitive_key(key) and is_masked_secret(value):
                continue
            updates_str[key] = value
        if not updates_str:
            return

        env_path.parent.mkdir(parents=True, exist_ok=True)
        lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
        updated_keys = set()
        new_lines = []

        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                new_lines.append(line)
                continue
            if "=" in stripped:
                key = stripped.split("=", 1)[0].strip()
                if key in updates_str:
                    new_lines.append(f"{key}={_format_env_value(updates_str[key])}")
                    updated_keys.add(key)
                    continue
            new_lines.append(line)

        # Append keys not found in existing file
        for k, v in updates_str.items():
            if k not in updated_keys:
                new_lines.append(f"{k}={_format_env_value(v)}")

        tmp_path = env_path.with_name(f"{env_path.name}.tmp")
        tmp_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        os.replace(tmp_path, env_path)

    def refresh_runtime_env(self, *, force: bool = False) -> bool:
        """Refresh safe runtime knobs from .env for long-lived worker processes."""
        now = time.monotonic()
        if not force and now - self._runtime_env_last_checked < RUNTIME_ENV_REFRESH_MIN_SECONDS:
            return False
        self._runtime_env_last_checked = now

        env_path = self.project_root / ".env"
        if not env_path.exists():
            return False
        try:
            mtime = env_path.stat().st_mtime
        except OSError:
            return False
        if not force and mtime <= self._runtime_env_last_mtime:
            return False

        values = dotenv_values(env_path)
        changed = False

        def update_int(key: str, attr: str, min_value: int, max_value: int) -> None:
            nonlocal changed
            raw = values.get(key)
            if raw is None:
                return
            try:
                value = int(str(raw).strip())
            except (TypeError, ValueError):
                return
            value = min(max(value, min_value), max_value)
            if getattr(self, attr) != value:
                setattr(self, attr, value)
                changed = True

        update_int("DECISION_INTERVAL_SECONDS", "decision_interval_seconds", 10, 3600)
        update_int(
            "MARKET_ANALYSIS_WATCHDOG_SECONDS",
            "market_analysis_watchdog_seconds",
            60,
            1800,
        )
        update_int(
            "POSITION_ANALYSIS_WATCHDOG_SECONDS",
            "position_analysis_watchdog_seconds",
            60,
            1800,
        )
        self._runtime_env_last_mtime = mtime
        return changed

    def update_symbols(self, new_symbols: list[str]) -> None:
        """Update symbols at runtime and persist to .env."""
        self.symbols = new_symbols
        self.update_env_file({"SYMBOLS": json.dumps(new_symbols)})


# Singleton
settings = Settings()
