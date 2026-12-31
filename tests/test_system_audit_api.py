from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from config.settings import settings
from db.session import close_db, get_session_ctx, init_db
from models.trade import Position
from services.trading_params import DEFAULT_TRADING_PARAMS
from web_dashboard.api import dashboard as dashboard_api
from web_dashboard.api import system_audit

AuditFactory = Callable[[], Awaitable[dict[str, Any]]]


def test_okx_reconciliation_dashboard_scan_capacity_covers_current_history() -> None:
    assert system_audit.OKX_RECONCILIATION_AUDIT_MAX_CLOSE_ORDERS >= 2000


def test_training_scheduler_scope_does_not_promote_paused_trading_loops_to_required_stale() -> None:
    scope = system_audit._training_scheduler_scope(
        {
            "stale_scheduler_ids": [
                "platform_model_training_loop",
                "local_ai_tools_auto_train",
            ]
        }
    )

    assert scope["required_stale"] is False
    assert scope["required_stale_scheduler_ids"] == []
    assert scope["optional_stale_scheduler_ids"] == [
        "local_ai_tools_auto_train",
        "platform_model_training_loop",
    ]


def test_required_audit_card_reuses_recent_completed_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked_at = datetime.now(UTC) - timedelta(seconds=15)
    model_status = {
        "artifact_version": "current-artifact",
        "artifact_lifecycle": "shadow",
        "available": True,
        "live_ml_ready": False,
    }
    monkeypatch.setattr(
        system_audit,
        "MLSignalService",
        lambda: SimpleNamespace(status_metadata=lambda: model_status),
    )
    monkeypatch.setattr(
        system_audit,
        "_load_canonical_audit_snapshot",
        lambda: (
            checked_at,
            {
                "status": "ok",
                "checked_at": checked_at.isoformat(),
                "cards": [
                    {
                        "key": "model_training",
                        "status": "ok",
                        "details": {
                            "optimization_target": "fee_after_return",
                            "local_ml_profit_quality": dict(model_status),
                        },
                    }
                ],
            },
        ),
    )

    card = system_audit._cached_required_audit_card("model_training")

    assert card is not None
    assert card["status"] == "ok"
    assert card["details"]["report_source"] == "persisted_audit"
    assert card["details"]["report_age_seconds"] >= 15
    assert card["details"][system_audit.REQUIRED_AUDIT_GENERATED_AT_KEY]


@pytest.mark.parametrize(
    "current_status",
    [
        {
            "artifact_version": "replacement-artifact",
            "artifact_lifecycle": "active",
            "available": True,
            "live_ml_ready": True,
        },
        {
            "artifact_version": "previous-artifact",
            "artifact_lifecycle": "shadow",
            "available": True,
            "live_ml_ready": False,
        },
        {"available": False},
    ],
)
def test_required_model_audit_rejects_cache_after_artifact_or_permission_change(
    monkeypatch: pytest.MonkeyPatch,
    current_status: dict[str, Any],
) -> None:
    checked_at = datetime.now(UTC) - timedelta(seconds=15)
    monkeypatch.setattr(
        system_audit,
        "_load_canonical_audit_snapshot",
        lambda: (
            checked_at,
            {
                "cards": [
                    {
                        "key": "model_training",
                        "status": "ok",
                        "details": {
                            "local_ml_profit_quality": {
                                "artifact_version": "previous-artifact",
                                "artifact_lifecycle": "active",
                                "available": True,
                                "live_ml_ready": True,
                            },
                        },
                    }
                ],
            },
        ),
    )
    monkeypatch.setattr(
        system_audit,
        "MLSignalService",
        lambda: SimpleNamespace(status_metadata=lambda: current_status),
    )

    assert system_audit._cached_required_audit_card("model_training") is None


def test_required_audit_card_expires_on_its_own_generation_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card carried forward by many snapshots must age out by its own clock.

    Regression: reuse used only the snapshot ``checked_at``, which is refreshed
    every run, so an obsolete card structure could be replayed indefinitely.
    """

    snapshot_checked_at = datetime.now(UTC)
    card_generated_at = datetime.now(UTC) - timedelta(
        seconds=system_audit.REQUIRED_AUDIT_SNAPSHOT_MAX_AGE_SECONDS + 30
    )
    monkeypatch.setattr(
        system_audit,
        "_load_canonical_audit_snapshot",
        lambda: (
            snapshot_checked_at,
            {
                "status": "ok",
                "checked_at": snapshot_checked_at.isoformat(),
                "cards": [
                    {
                        "key": "model_training",
                        "status": "ok",
                        "details": {
                            system_audit.REQUIRED_AUDIT_GENERATED_AT_KEY: card_generated_at.isoformat()
                        },
                    }
                ],
            },
        ),
    )

    assert system_audit._cached_required_audit_card("model_training") is None


@pytest.mark.asyncio
async def test_required_audit_stamps_generated_at_on_fresh_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        system_audit,
        "_cached_required_audit_card",
        lambda _key: None,
    )

    async def live_audit() -> dict[str, Any]:
        return {"status": "ok", "details": {}}

    card = await system_audit._run_required_audit("model_training", live_audit)

    assert card["details"][system_audit.REQUIRED_AUDIT_GENERATED_AT_KEY]


def test_required_audit_card_does_not_reuse_deferred_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        system_audit,
        "_load_canonical_audit_snapshot",
        lambda: None,
    )

    assert system_audit._cached_required_audit_card("position_capacity_release") is None


@pytest.mark.asyncio
async def test_required_audit_force_fresh_bypasses_completed_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        system_audit,
        "_cached_required_audit_card",
        lambda _key: {"status": "warning", "details": {"report_source": "persisted_audit"}},
    )
    calls = 0

    async def live_audit() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"status": "ok", "details": {"report_source": "live"}}

    card = await system_audit._run_required_audit(
        "model_training",
        live_audit,
        force_fresh=True,
    )

    assert calls == 1
    assert card["details"]["report_source"] == "live"


def test_dashboard_system_audit_payload_drops_unrendered_heavy_card_inputs() -> None:
    payload = {
        "status": "warning",
        "cards": [
            {
                "key": "phase3_paper_resume_observation",
                "details": {
                    "status": "observing",
                    "paper_active": True,
                    "inputs": {"rows": [1] * 10_000},
                    "effective_blockers": ["x"],
                },
            },
            {
                "key": "model_training",
                "details": {
                    "hard_failure": False,
                    "governance_status": "ok",
                    "local_ai_tools": {"available": True},
                    "source_warnings": [{"name": "required"}],
                    "optional_source_warnings": [{"name": str(index)} for index in range(20)],
                    "model_critical_items": [],
                    "model_registry": {"models": [1] * 10_000},
                    "specialist_shadow_evaluation": {"rows": [1] * 10_000},
                },
            },
        ],
    }

    compact = system_audit._dashboard_system_audit_payload(payload)
    observation = compact["cards"][0]["details"]
    training = compact["cards"][1]["details"]

    assert observation == {
        "status": "observing",
        "paper_active": True,
        "effective_blockers": ["x"],
    }
    assert training["local_ai_tools"] == {"available": True}
    assert len(training["optional_source_warnings"]) == 8
    assert "model_registry" not in training
    assert "specialist_shadow_evaluation" not in training


def test_artifact_wait_is_observing_only_when_runtime_contract_is_explicit() -> None:
    child_names = (
        "profit_prediction",
        "time_series_prediction",
        "sentiment_analysis",
        "exit_advice",
    )
    card = {
        "key": "phase3_paper_resume_preflight",
        "status": "critical",
        "details": {
            "consumed_after_resume": True,
            "effective_blockers": [{"code": "phase3_quant_api_child_endpoints_unavailable"}],
            "inputs": {
                "platform_runtime": {
                    "local_ai_tools": {
                        "available": True,
                        "service_available": True,
                        "transport_status": "ok",
                        "model_bundle_available": False,
                        "child_endpoints": {
                            name: {
                                "status": "artifact_unavailable",
                                "error": "model_bundle_unavailable",
                            }
                            for name in child_names
                        },
                    }
                }
            },
        },
    }

    state, label = system_audit._issue_ledger_state(card, cards_by_key={card["key"]: card})

    assert state == "observing"
    assert "模型产物" in label

    card["details"]["inputs"]["platform_runtime"]["local_ai_tools"]["transport_status"] = (
        "unavailable"
    )
    state, _label = system_audit._issue_ledger_state(card, cards_by_key={card["key"]: card})
    assert state == "unresolved"


@pytest.fixture(autouse=True)
def _stable_model_training_scheduler_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        system_audit.MODEL_TRAINING_STATE_STORE,
        "read",
        lambda: {
            "status": "ok",
            "state_file_available": True,
            "heartbeat_stale": False,
            "training_timeout_exceeded": False,
            "models": {},
            "schedulers": {},
        },
    )


def _trade_contract_details_ok() -> dict[str, Any]:
    return {
        "audit_only": True,
        "read_only": True,
        "live_entry_mutation": False,
        "live_exit_mutation": False,
        "can_bypass_risk_controls": False,
        "policy": {
            "paper_entry_requires_model_promotion": False,
            "paper_entry_requires_historical_fee_after_quality_permission": True,
            "paper_normal_entry_requires_positive_return_lcb": True,
            "paper_validated_entry_requires_positive_return_lcb": True,
            "paper_downside_return_is_sizing_stress": True,
            "paper_quality_observation_requires_positive_expected_net_return": True,
            "paper_quality_observation_requires_positive_return_lcb": False,
            "paper_quality_observation_allows_non_positive_return_lcb": True,
            "paper_entry_requires_profit_factor": True,
            "paper_entry_requires_positive_expected_net_return": True,
            "paper_entry_requires_current_execution_cost": True,
            "live_entry_requires_production_trade_gate": True,
            "live_entry_requires_positive_fee_after_return": True,
            "live_entry_requires_positive_return_lcb": True,
            "live_entry_requires_current_execution_cost": True,
            "entry_requires_dynamic_risk_budget": True,
            "entry_requires_complete_provenance": True,
            "exit_requires_position_economics": True,
            "exit_requires_dynamic_close_fraction": True,
            "filled_order_link_required": True,
        },
        "summary": {
            "decision_count": 12,
            "executed_entry_count": 2,
            "entry_contract_ready_count": 2,
            "executed_exit_count": 1,
            "exit_contract_ready_count": 1,
            "contract_violation_count": 0,
            "realized_net_pnl_usdt": 1.2,
        },
        "violation_reason_counts": {},
    }


def _patch_okx_daily_report_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    payload: dict[str, Any] | None = None,
) -> None:
    data_dir = tmp_path / "data"
    latest_path = data_dir / "okx_daily_reconciliation_reports" / "latest.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    if payload is not None:
        latest_path.write_text(json.dumps(payload), encoding="utf-8")

    class SettingsProxy:
        def __init__(self, wrapped: Any) -> None:
            self._wrapped = wrapped
            self.data_dir = data_dir

        def __getattr__(self, name: str) -> Any:
            return getattr(self._wrapped, name)

    monkeypatch.setattr(system_audit, "settings", SettingsProxy(system_audit.settings))


def _patch_specialist_shadow_report_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    payload: dict[str, Any] | None = None,
) -> None:
    data_dir = tmp_path / "data"
    latest_path = data_dir / "phase3" / "specialist_shadow_evaluation_latest.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    if payload is not None:
        latest_path.write_text(json.dumps(payload), encoding="utf-8")

    class SettingsProxy:
        def __init__(self, wrapped: Any) -> None:
            self._wrapped = wrapped
            self.data_dir = data_dir

        def __getattr__(self, name: str) -> Any:
            return getattr(self._wrapped, name)

    monkeypatch.setattr(system_audit, "settings", SettingsProxy(system_audit.settings))
    monkeypatch.setattr(
        system_audit,
        "SPECIALIST_SHADOW_EVALUATION_ALT_REL_PATH",
        str(tmp_path / "missing-specialist-shadow-report.json"),
    )


def _patch_phase3_resume_reports_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    *,
    now: datetime,
) -> None:
    data_dir = tmp_path / "data"
    go_no_go_path = data_dir / "phase3_go_no_go_reports" / "latest.json"
    preflight_path = data_dir / "phase3_paper_resume_preflight_reports" / "latest.json"
    go_no_go_path.parent.mkdir(parents=True, exist_ok=True)
    preflight_path.parent.mkdir(parents=True, exist_ok=True)
    go_no_go_path.write_text(
        json.dumps(
            {
                "status": "paper_resume_ready",
                "checked_at": now.isoformat(),
                "go_no_go": {
                    "status": "paper_resume_ready",
                    "can_start_paper_with_operator_approval": True,
                    "blockers": [],
                },
            }
        ),
        encoding="utf-8",
    )
    preflight_path.write_text(
        json.dumps(
            {
                "status": "ready",
                "checked_at": now.isoformat(),
                "can_resume_paper": True,
                "blockers": [],
            }
        ),
        encoding="utf-8",
    )

    class SettingsProxy:
        def __init__(self, wrapped: Any) -> None:
            self._wrapped = wrapped
            self.data_dir = data_dir

        def __getattr__(self, name: str) -> Any:
            return getattr(self._wrapped, name)

    monkeypatch.setattr(system_audit, "settings", SettingsProxy(system_audit.settings))


def _async_card(
    key: str,
    status: str,
    summary: str,
    *,
    title: str | None = None,
    evidence_value: int = 1,
) -> AuditFactory:
    async def factory() -> dict[str, Any]:
        if key == "trade_execution_contract":
            details = _trade_contract_details_ok()
        else:
            details = {}
        return system_audit._audit_card(
            key,
            title or key,
            status,
            summary,
            details=details,
            evidence=[{"label": "样本", "value": evidence_value}],
            next_actions=[f"处理 {key}"],
        )

    return factory


def _patch_historical_trade_fact_audit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    report: dict[str, Any] | None = None,
) -> None:
    payload = report or {
        "status": "clean",
        "read_only": True,
        "audit_only": True,
        "cleanup_mode": "quarantine_not_delete",
        "training_policy": "current_training_epoch_only",
        "checked_closed_positions": 0,
        "trainable_closed_positions": 0,
        "quarantined_closed_positions": 0,
        "can_delete_history": False,
        "can_apply_repair": False,
    }

    class FakeHistoricalTradeFactAuditService:
        def __init__(self, *, lookback_days: int, limit: int) -> None:
            assert lookback_days == system_audit.HISTORICAL_TRADE_FACT_AUDIT_DAYS
            assert limit == system_audit.HISTORICAL_TRADE_FACT_AUDIT_LIMIT

        async def report(self) -> dict[str, Any]:
            return dict(payload)

    monkeypatch.setattr(
        system_audit,
        "HistoricalTradeFactAuditService",
        FakeHistoricalTradeFactAuditService,
    )


def _patch_artifact_retirement_audit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    report: dict[str, Any] | None = None,
) -> None:
    payload = report or {
        "status": "ready",
        "read_only": True,
        "audit_only": True,
        "raw_artifacts_preserved": True,
        "can_delete_artifacts": False,
        "training_policy": "current_training_epoch_only",
        "artifact_count": 1,
        "phase3_compatible_count": 1,
        "retired_or_untrusted_count": 0,
        "status_counts": {"phase3_compatible": 1},
        "artifacts": [],
        "retired_or_untrusted_samples": [],
    }

    class FakeArtifactRetirementAuditService:
        async def report(self) -> dict[str, Any]:
            return dict(payload)

    monkeypatch.setattr(
        system_audit,
        "ArtifactRetirementAuditService",
        FakeArtifactRetirementAuditService,
    )


def _patch_phase3_server_migration_audit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: str = "ok",
) -> None:
    monkeypatch.setattr(
        system_audit,
        "_phase3_server_migration_audit",
        _async_card(
            "phase3_server_migration",
            status,
            "Phase 3 server reset/migration gate normal",
            title="Phase 3 server reset/migration gate",
        ),
    )


def _patch_phase3_model_server_readiness_audit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: str = "ok",
) -> None:
    monkeypatch.setattr(
        system_audit,
        "_phase3_model_server_readiness_audit",
        _async_card(
            "phase3_model_server_readiness",
            status,
            "Phase 3 quant model-server readiness normal",
            title="Phase 3 quant model-server readiness",
        ),
    )


def _patch_phase3_paper_resume_preflight_audit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: str = "ok",
) -> None:
    monkeypatch.setattr(
        system_audit,
        "_phase3_paper_resume_preflight_audit",
        _async_card(
            "phase3_paper_resume_preflight",
            status,
            "Phase 3 paper resume hard gate normal",
            title="Phase 3 paper resume hard gate",
        ),
    )


def _patch_phase3_paper_resume_observation_audit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: str = "ok",
) -> None:
    monkeypatch.setattr(
        system_audit,
        "_phase3_paper_resume_observation_audit",
        _async_card(
            "phase3_paper_resume_observation",
            status,
            "Phase 3 paper observation normal",
            title="Phase 3 paper observation",
        ),
    )


def _patch_phase3_stage_handoff_audit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: str = "warning",
    stage_status: str = "paper_start_ready",
) -> None:
    async def factory() -> dict[str, Any]:
        return system_audit._audit_card(
            "phase3_stage_handoff",
            "Phase 3 stage handoff",
            status,
            "Phase 3 stage handoff is paper-start ready and waiting for operator approval.",
            details={
                "status": stage_status,
                "stage": "paper_start_pending_operator_approval",
                "read_only": True,
                "audit_only": True,
                "starts_trading_service": False,
                "submits_orders": False,
                "changes_model_routing": False,
                "can_start_paper_with_operator_approval": stage_status == "paper_start_ready",
                "can_enter_canary_with_operator_approval": False,
                "can_enter_live": False,
                "blockers": [],
                "warnings": [],
            },
            evidence=[
                {"label": "Stage", "value": "paper_start_pending_operator_approval"},
                {"label": "Can start paper", "value": stage_status == "paper_start_ready"},
                {"label": "Can enter canary", "value": False},
                {"label": "Can enter live", "value": False},
            ],
        )

    monkeypatch.setattr(system_audit, "_phase3_stage_handoff_audit", factory)


@pytest.mark.asyncio
async def test_phase3_stage_handoff_uses_current_go_no_go_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakePhase3StageHandoffService:
        def report(self, *, go_no_go_report: dict[str, Any] | None = None) -> dict[str, Any]:
            captured.update(go_no_go_report or {})
            return {
                "status": "dynamic_return_ready",
                "stage": "observation_only",
                "ready": True,
                "blockers": [],
                "warnings": [],
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3StageHandoffService",
        FakePhase3StageHandoffService,
    )
    card = await system_audit._phase3_stage_handoff_audit_from_cards(
        [
            system_audit._audit_card(
                "phase3_go_no_go",
                "gate",
                "ok",
                "ready",
                details={
                    "status": "go",
                    "ready": True,
                    "blockers": [],
                },
            )
        ]
    )

    assert captured["status"] == "go"
    assert captured["ready"] is True
    assert datetime.fromisoformat(captured["checked_at"]) <= datetime.now(UTC)
    assert captured["report_path"] == "current_system_audit"
    assert card["status"] == "ok"
    assert card["details"]["observing"] is True


@pytest.mark.asyncio
async def test_audit_maybe_async_times_out_slow_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def slow_audit() -> dict[str, Any]:
        import asyncio

        await asyncio.sleep(0.05)
        return system_audit._audit_card("slow", "slow", "ok", "late")

    monkeypatch.setattr(system_audit, "SYSTEM_AUDIT_SECTION_TIMEOUT_SECONDS", 0.01)

    with pytest.raises(TimeoutError):
        await system_audit._audit_maybe_async(slow_audit)


def test_system_audit_exception_cards_are_actionable_and_grouped() -> None:
    cards: list[dict[str, Any]] = []
    grouped: dict[str, dict[str, Any]] = {}
    first = TimeoutError("system audit collection budget exhausted before section started")
    second = TimeoutError("system audit collection budget exhausted before section started")

    system_audit._append_audit_exception_card(
        cards,
        grouped,
        "model_expert_health",
        first,
    )
    system_audit._append_audit_exception_card(
        cards,
        grouped,
        "model_expert_competition",
        second,
    )

    assert len(cards) == 1
    card = cards[0]
    assert card["title"] == "专家模型健康"
    assert card["summary"] == "巡检耗时较长，已保留现有结果并安排下轮重试。"
    assert card["details"]["affected_section_keys"] == [
        "model_expert_health",
        "model_expert_competition",
    ]
    assert card["details"]["affected_section_count"] == 2
    assert card["details"]["timeout"] is True
    assert card["details"]["observing"] is True


@pytest.mark.asyncio
async def test_system_audit_runs_heavy_diagnostics_serially_after_regular_sections() -> None:
    import asyncio

    running = 0
    max_running = 0
    events: list[str] = []

    async def make_card(key: str, delay: float = 0.0):
        nonlocal running, max_running
        running += 1
        max_running = max(max_running, running)
        events.append(f"start:{key}")
        if delay:
            await asyncio.sleep(delay)
        events.append(f"finish:{key}")
        running -= 1
        return system_audit._audit_card(key, key, "ok", f"{key} ok")

    specs = [
        ("model_expert_health", lambda: make_card("model_expert_health", 0.01)),
        ("model_expert_competition", lambda: make_card("model_expert_competition", 0.01)),
        ("runtime_text_integrity", lambda: make_card("runtime_text_integrity", 0.01)),
    ]

    result = await system_audit._run_audit_specs(specs, max_concurrency=1)

    assert set(result) == {
        "model_expert_health",
        "model_expert_competition",
        "runtime_text_integrity",
    }
    assert max_running == 1
    assert events == [
        "start:model_expert_health",
        "finish:model_expert_health",
        "start:model_expert_competition",
        "finish:model_expert_competition",
        "start:runtime_text_integrity",
        "finish:runtime_text_integrity",
    ]


@pytest.mark.asyncio
async def test_system_audit_runs_database_diagnostics_serially() -> None:
    import asyncio

    running = 0
    max_running = 0
    events: list[str] = []

    async def make_card(key: str):
        nonlocal running, max_running
        running += 1
        max_running = max(max_running, running)
        events.append(f"start:{key}")
        await asyncio.sleep(0)
        events.append(f"finish:{key}")
        running -= 1
        return system_audit._audit_card(key, key, "ok", f"{key} ok")

    specs = [
        (key, lambda key=key: make_card(key))
        for key in (
            "trade_loop",
            "market_data",
            "strategy_quality",
            "model_training",
            "crypto_feature_coverage",
        )
    ]

    result = await system_audit._run_audit_specs(specs, max_concurrency=1)

    assert set(result) == {key for key, _factory in specs}
    assert max_running == 1
    assert events == [
        "start:trade_loop",
        "finish:trade_loop",
        "start:market_data",
        "finish:market_data",
        "start:strategy_quality",
        "finish:strategy_quality",
        "start:model_training",
        "finish:model_training",
        "start:crypto_feature_coverage",
        "finish:crypto_feature_coverage",
    ]


@pytest.mark.asyncio
async def test_system_audit_records_section_timings() -> None:
    import asyncio

    timings: dict[str, float] = {}

    async def make_card(key: str) -> dict[str, Any]:
        await asyncio.sleep(0)
        return system_audit._audit_card(key, key, "ok", f"{key} ok")

    result = await system_audit._run_audit_specs(
        [
            ("trade_loop", lambda: make_card("trade_loop")),
            ("market_data", lambda: make_card("market_data")),
        ],
        max_concurrency=2,
        timings=timings,
    )

    assert set(result) == {"trade_loop", "market_data"}
    assert set(timings) == {"trade_loop", "market_data"}
    assert all(value >= 0 for value in timings.values())


@pytest.mark.asyncio
async def test_system_audit_shared_slot_wait_obeys_collection_deadline() -> None:
    shared_semaphore = asyncio.Semaphore(0)
    started = time.perf_counter()

    result = await system_audit._run_audit_specs(
        [("position_capacity_release", lambda: {"status": "ok"})],
        shared_semaphore=shared_semaphore,
        deadline=started + 0.01,
    )

    assert isinstance(result["position_capacity_release"], TimeoutError)
    assert "waiting for a shared slot" in str(result["position_capacity_release"])
    assert time.perf_counter() - started < 0.2


def test_system_audit_orders_database_diagnostics_before_required_training() -> None:
    assert system_audit.EARLY_DB_AUDIT_KEYS == ("production_source_health",)
    assert system_audit.REQUIRED_AUDIT_KEYS == (
        "position_capacity_release",
        "model_training",
    )
    assert (
        system_audit.REQUIRED_AUDIT_MAX_CONCURRENCY
        == system_audit.SYSTEM_AUDIT_DB_MAX_CONCURRENCY
        == 1
    )


@pytest.mark.asyncio
async def test_system_audit_runs_priority_database_cards_without_overlap() -> None:
    events: list[str] = []
    active = 0
    max_active = 0

    def factory(key: str) -> AuditFactory:
        async def run() -> dict[str, Any]:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            events.append(f"start:{key}")
            try:
                await asyncio.sleep(0.005)
                return {"key": key, "status": "ok"}
            finally:
                events.append(f"finish:{key}")
                active -= 1

        return run

    specs = [
        ("model_training", factory("model_training")),
        ("trade_loop", factory("trade_loop")),
        ("production_source_health", factory("production_source_health")),
        ("position_capacity_release", factory("position_capacity_release")),
    ]
    timings: dict[str, float] = {}
    results = await system_audit._run_system_audit_sections(
        specs,
        timings=timings,
        deadline=time.perf_counter() + 1,
    )

    assert events == [
        "start:production_source_health",
        "finish:production_source_health",
        "start:position_capacity_release",
        "finish:position_capacity_release",
        "start:model_training",
        "finish:model_training",
        "start:trade_loop",
        "finish:trade_loop",
    ]
    assert max_active == 1
    assert set(results) == {key for key, _ in specs}
    assert set(timings) == set(results)


@pytest.mark.asyncio
async def test_system_audit_uses_section_contract_timeout_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    async def slow_model_training() -> dict[str, Any]:
        await asyncio.sleep(0.03)
        return system_audit._audit_card(
            "model_training",
            "model_training",
            "ok",
            "completed within its declared budget",
        )

    monkeypatch.setattr(system_audit, "SYSTEM_AUDIT_SECTION_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setitem(
        system_audit.SYSTEM_AUDIT_SECTION_TIMEOUT_OVERRIDES,
        "model_training",
        0.1,
    )

    result = await system_audit._run_audit_specs(
        [("model_training", slow_model_training)],
        max_concurrency=1,
    )

    assert result["model_training"]["status"] == "ok"


@pytest.mark.asyncio
async def test_model_training_background_probe_exception_is_consumed() -> None:
    import asyncio

    async def fail() -> None:
        raise TimeoutError("probe timeout")

    task = asyncio.create_task(fail())
    task.add_done_callback(system_audit._consume_background_task_exception)
    await asyncio.sleep(0)

    assert task.done() is True
    assert isinstance(task.exception(), TimeoutError)


@pytest.mark.asyncio
async def test_system_audit_collect_uses_process_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    running = 0
    max_running = 0
    calls: list[str] = []

    async def fake_collect_unlocked(
        *,
        record_history: bool = True,
        source: str = "api",
        fresh_required_audits: bool = False,
    ) -> dict[str, Any]:
        nonlocal running, max_running
        running += 1
        max_running = max(max_running, running)
        calls.append(f"start:{source}")
        await asyncio.sleep(0)
        calls.append(f"finish:{source}")
        running -= 1
        return {
            "status": "ok",
            "summary": {},
            "cards": [],
            "nodes": [],
            "source": source,
            "record_history": record_history,
            "fresh_required_audits": fresh_required_audits,
        }

    monkeypatch.setattr(
        system_audit,
        "_collect_system_audit_status_unlocked",
        fake_collect_unlocked,
    )

    first, second = await asyncio.gather(
        system_audit.collect_system_audit_status(record_history=False, source="first"),
        system_audit.collect_system_audit_status(record_history=False, source="second"),
    )

    assert first["source"] == "first"
    assert second["source"] == "second"
    assert max_running == 1
    assert calls == [
        "start:first",
        "finish:first",
        "start:second",
        "finish:second",
    ]


@pytest.mark.asyncio
async def test_phase3_server_migration_audit_blocks_go_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePhase3ServerMigrationAuditService:
        def __init__(self, *, timeout_seconds: int) -> None:
            assert timeout_seconds == system_audit.PHASE3_SERVER_MIGRATION_AUDIT_TIMEOUT_SECONDS

        async def report(self) -> dict[str, Any]:
            return {
                "status": "blocked",
                "read_only": True,
                "audit_only": True,
                "can_mutate_remote": False,
                "can_delete_remote_data": False,
                "phase3_go_live_blocked": True,
                "remote_probe_available": True,
                "forbidden_path_count": 1,
                "forbidden_service_count": 1,
                "legacy_process_count": 0,
                "migration_manifest": {"present": False, "item_count": 0},
                "blockers": [
                    {
                        "code": "reset_marker_missing",
                        "severity": "blocking",
                        "message": "full reset evidence is missing",
                    }
                ],
                "warnings": [],
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3ServerMigrationAuditService",
        FakePhase3ServerMigrationAuditService,
    )

    card = await system_audit._phase3_server_migration_audit()
    state, label = system_audit._issue_ledger_state(card, cards_by_key={card["key"]: card})

    assert card["key"] == "phase3_server_migration"
    assert card["status"] == "warning"
    assert card["details"]["phase3_go_live_blocked"] is True
    assert card["details"]["can_delete_remote_data"] is False
    assert card["evidence"][0]["value"] is True
    assert state == "unresolved"
    assert "未修复" in label or "鏈慨澶" in label


@pytest.mark.asyncio
async def test_phase3_server_migration_does_not_observe_legacy_takeover_as_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePhase3ServerMigrationAuditService:
        def __init__(self, *, timeout_seconds: int) -> None:
            assert timeout_seconds == system_audit.PHASE3_SERVER_MIGRATION_AUDIT_TIMEOUT_SECONDS

        async def report(self) -> dict[str, Any]:
            return {
                "status": "ready",
                "read_only": True,
                "audit_only": True,
                "can_mutate_remote": False,
                "can_delete_remote_data": False,
                "phase3_go_live_blocked": False,
                "deployment_contract": "old_one_gpu_timesfm_takeover",
                "old_takeover": {
                    "active": True,
                    "service_ready": True,
                    "endpoint_ready": True,
                    "artifact_ready": True,
                },
                "forbidden_path_count": 0,
                "forbidden_service_count": 0,
                "legacy_process_count": 0,
                "legacy_data_path_count": 3,
                "migration_manifest": {"present": False, "item_count": 0},
                "blockers": [],
                "warnings": [
                    {
                        "code": "old_model_server_takeover_active",
                        "severity": "warning",
                        "message": "temporary takeover remains active",
                    }
                ],
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3ServerMigrationAuditService",
        FakePhase3ServerMigrationAuditService,
    )

    card = await system_audit._phase3_server_migration_audit()
    state, label = system_audit._issue_ledger_state(card, cards_by_key={card["key"]: card})

    assert card["status"] == "warning"
    assert card["details"]["observing"] is False
    assert "under observation" not in card["summary"]
    assert state == "unresolved"
    assert label


@pytest.mark.asyncio
async def test_phase3_server_migration_accepts_policy_preserved_isolated_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePhase3ServerMigrationAuditService:
        def __init__(self, *, timeout_seconds: int) -> None:
            assert timeout_seconds == system_audit.PHASE3_SERVER_MIGRATION_AUDIT_TIMEOUT_SECONDS

        async def report(self) -> dict[str, Any]:
            return {
                "status": "ready",
                "read_only": True,
                "audit_only": True,
                "can_mutate_remote": False,
                "can_delete_remote_data": False,
                "phase3_go_live_blocked": False,
                "remote_probe_available": True,
                "legacy_data_path_count": 3,
                "forbidden_service_count": 0,
                "legacy_process_count": 0,
                "migration_manifest": {"present": True, "item_count": 1},
                "blockers": [],
                "warnings": [
                    {
                        "code": "legacy_data_paths_preserved",
                        "severity": "warning",
                        "message": "旧数据路径按策略隔离保留。",
                    }
                ],
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3ServerMigrationAuditService",
        FakePhase3ServerMigrationAuditService,
    )

    card = await system_audit._phase3_server_migration_audit()
    state, label = system_audit._issue_ledger_state(card, cards_by_key={card["key"]: card})

    assert card["status"] == "ok"
    assert card["details"]["observing"] is False
    assert len(card["details"]["expected_isolation_warnings"]) == 1
    assert card["details"]["unexpected_warnings"] == []
    assert state == "fixed"
    assert "已修复" in label


@pytest.mark.asyncio
async def test_phase3_model_server_readiness_audit_warns_service_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePhase3ModelServerReadinessAuditService:
        def __init__(self, *, timeout_seconds: int) -> None:
            assert timeout_seconds == system_audit.PHASE3_MODEL_SERVER_READINESS_TIMEOUT_SECONDS

        async def report(self) -> dict[str, Any]:
            return {
                "status": "artifact_ready_service_pending",
                "read_only": True,
                "audit_only": True,
                "can_mutate_remote": False,
                "can_start_services": False,
                "can_change_live_routing": False,
                "live_routing_enabled": False,
                "artifact_ready": True,
                "runtime_ready": False,
                "phase3_model_service_go_live_blocked": True,
                "gpu_count": 8,
                "required_slot_ready_count": 6,
                "required_slot_count": 6,
                "active_endpoint_count": 0,
                "blockers": [],
                "warnings": [
                    {
                        "code": "model_services_not_running",
                        "severity": "warning",
                        "message": "services pending",
                    }
                ],
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3ModelServerReadinessAuditService",
        FakePhase3ModelServerReadinessAuditService,
    )

    card = await system_audit._phase3_model_server_readiness_audit()
    state, _label = system_audit._issue_ledger_state(card, cards_by_key={card["key"]: card})

    assert card["key"] == "phase3_model_server_readiness"
    assert card["status"] == "warning"
    assert card["details"]["artifact_ready"] is True
    assert card["details"]["runtime_ready"] is False
    assert card["details"]["phase3_model_service_go_live_blocked"] is True
    assert card["evidence"][0]["value"] is True
    assert card["evidence"][1]["value"] is False
    assert state == "unresolved"


@pytest.mark.asyncio
async def test_phase3_model_server_readiness_audit_uses_verified_latest_when_probe_env_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verified_latest = {
        "status": "ready",
        "artifact_ready": True,
        "runtime_ready": True,
        "phase3_model_service_go_live_blocked": False,
        "remote_probe_available": True,
        "gpu_count": 8,
        "required_slot_ready_count": 6,
        "required_slot_count": 6,
        "active_endpoint_count": 3,
        "blockers": [],
        "warnings": [],
    }

    class FakePhase3ModelServerReadinessAuditService:
        def __init__(self, *, timeout_seconds: int) -> None:
            assert timeout_seconds == system_audit.PHASE3_MODEL_SERVER_READINESS_TIMEOUT_SECONDS

        async def report(self) -> dict[str, Any]:
            return {
                "status": "unverified",
                "artifact_ready": False,
                "runtime_ready": False,
                "phase3_model_service_go_live_blocked": True,
                "remote_probe_available": False,
                "error": "BB_SECURE_SETTINGS_KEY is required for encrypted settings",
                "blockers": [
                    {
                        "code": "model_server_config_error",
                        "severity": "blocking",
                        "message": "config unavailable",
                    }
                ],
                "warnings": [],
            }

    monkeypatch.setattr(
        system_audit,
        "_load_phase3_model_server_readiness_latest_report",
        lambda: dict(verified_latest),
    )
    monkeypatch.setattr(
        system_audit,
        "Phase3ModelServerReadinessAuditService",
        FakePhase3ModelServerReadinessAuditService,
    )

    card = await system_audit._phase3_model_server_readiness_audit()
    state, _label = system_audit._issue_ledger_state(card, cards_by_key={card["key"]: card})

    assert card["status"] == "ok"
    assert card["details"]["status"] == "ready"
    assert card["details"]["runtime_ready"] is True
    assert card["evidence"][3]["value"] == 8
    assert state == "fixed"


@pytest.mark.asyncio
async def test_phase3_paper_resume_preflight_audit_blocks_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePhase3PaperResumePreflightService:
        def __init__(self, *, model_server_timeout_seconds: int, **_kwargs: Any) -> None:
            assert model_server_timeout_seconds == (
                system_audit.PHASE3_MODEL_SERVER_READINESS_TIMEOUT_SECONDS
            )

        async def report(self) -> dict[str, Any]:
            return {
                "status": "blocked",
                "read_only": True,
                "audit_only": True,
                "mutates_database": False,
                "starts_trading_service": False,
                "submits_orders": False,
                "changes_model_routing": False,
                "can_resume_paper": False,
                "requires_operator_start": True,
                "blockers": [
                    {
                        "code": "okx_authoritative_sync_has_differences",
                        "severity": "blocking",
                        "message": "OKX differs from local facts.",
                    }
                ],
                "warnings": [],
                "summary": {
                    "okx_issue_count": 1,
                    "model_server_runtime_ready": True,
                    "phase3_quant_api_available": True,
                },
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3PaperResumePreflightService",
        FakePhase3PaperResumePreflightService,
    )

    card = await system_audit._phase3_paper_resume_preflight_audit()
    state, _label = system_audit._issue_ledger_state(card, cards_by_key={card["key"]: card})

    assert card["key"] == "phase3_paper_resume_preflight"
    assert card["status"] == "critical"
    assert card["details"]["can_resume_paper"] is False
    assert card["details"]["starts_trading_service"] is False
    assert card["details"]["submits_orders"] is False
    assert card["evidence"][0]["value"] is False
    assert card["evidence"][1]["value"] == 1
    assert state == "unresolved"


@pytest.mark.asyncio
async def test_phase3_paper_resume_preflight_audit_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePhase3PaperResumePreflightService:
        def __init__(self, *, model_server_timeout_seconds: int, **_kwargs: Any) -> None:
            assert model_server_timeout_seconds == (
                system_audit.PHASE3_MODEL_SERVER_READINESS_TIMEOUT_SECONDS
            )

        async def report(self) -> dict[str, Any]:
            return {
                "status": "ready",
                "read_only": True,
                "audit_only": True,
                "mutates_database": False,
                "starts_trading_service": False,
                "submits_orders": False,
                "changes_model_routing": False,
                "can_resume_paper": True,
                "requires_operator_start": True,
                "blockers": [],
                "warnings": [],
                "summary": {
                    "okx_issue_count": 0,
                    "model_server_runtime_ready": True,
                    "phase3_quant_api_available": True,
                },
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3PaperResumePreflightService",
        FakePhase3PaperResumePreflightService,
    )

    card = await system_audit._phase3_paper_resume_preflight_audit()

    assert card["status"] == "ok"
    assert card["details"]["can_resume_paper"] is True
    assert card["details"]["requires_operator_start"] is True


@pytest.mark.asyncio
async def test_phase3_paper_resume_preflight_audit_reuses_fresh_timer_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked_at = datetime.now(UTC).isoformat()
    persisted_report = {
        "checked_at": checked_at,
        "status": "blocked",
        "read_only": True,
        "audit_only": True,
        "mutates_database": False,
        "starts_trading_service": False,
        "submits_orders": False,
        "changes_model_routing": False,
        "can_resume_paper": False,
        "requires_operator_start": True,
        "blockers": [
            {
                "code": "paper_trading_already_active",
                "severity": "blocking",
                "message": "Preflight was already consumed.",
            }
        ],
        "warnings": [],
        "summary": {
            "okx_issue_count": 0,
            "model_server_runtime_ready": True,
            "phase3_quant_api_available": True,
        },
        "inputs": {
            "platform_server": {
                "services": [
                    {"name": "bb-paper-trading.service", "active": True},
                ]
            }
        },
    }

    class FailIfCalledPreflightService:
        def __init__(self, **_kwargs: Any) -> None:
            raise AssertionError("fresh timer report should avoid live preflight")

    monkeypatch.setattr(
        system_audit,
        "_read_latest_phase3_report",
        lambda _relative_path: dict(persisted_report),
    )
    monkeypatch.setattr(
        system_audit,
        "Phase3PaperResumePreflightService",
        FailIfCalledPreflightService,
    )

    card = await system_audit._phase3_paper_resume_preflight_audit()

    assert card["status"] == "ok"
    assert card["details"]["report_source"] == "persisted_timer"
    assert card["details"]["report_age_seconds"] >= 0
    assert card["details"]["consumed_after_resume"] is True


@pytest.mark.asyncio
async def test_phase3_paper_resume_preflight_force_live_ignores_fresh_timer_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persisted_report = {
        "checked_at": datetime.now(UTC).isoformat(),
        "status": "blocked",
        "can_resume_paper": False,
        "blockers": [{"code": "stale_preflight_blocker"}],
        "warnings": [],
    }
    live_report = {
        "status": "blocked",
        "can_resume_paper": False,
        "blockers": [
            {
                "code": "paper_trading_already_active",
                "severity": "blocking",
                "message": "Preflight was already consumed.",
            }
        ],
        "warnings": [],
        "summary": {
            "okx_issue_count": 0,
            "model_server_runtime_ready": True,
            "phase3_quant_api_available": True,
        },
        "inputs": {
            "platform_server": {
                "services": [
                    {"name": "bb-paper-trading.service", "active": True},
                ]
            }
        },
    }

    class FakePhase3PaperResumePreflightService:
        calls = 0

        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def report(self) -> dict[str, Any]:
            type(self).calls += 1
            return dict(live_report)

    monkeypatch.setattr(
        system_audit,
        "_read_latest_phase3_report",
        lambda _relative_path: dict(persisted_report),
    )
    monkeypatch.setattr(
        system_audit,
        "Phase3PaperResumePreflightService",
        FakePhase3PaperResumePreflightService,
    )

    card = await system_audit._phase3_paper_resume_preflight_audit(force_live=True)

    assert FakePhase3PaperResumePreflightService.calls == 1
    assert card["status"] == "ok"
    assert card["details"]["report_source"] == "live_probe"
    assert card["details"]["report_refresh_reason"] == ("explicit_fresh_system_audit")
    assert card["details"]["consumed_after_resume"] is True
    assert card["details"]["effective_blockers"] == []


@pytest.mark.asyncio
async def test_phase3_paper_resume_preflight_refreshes_persisted_okx_blocker_after_reconciliation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persisted_checked_at = datetime.now(UTC) - timedelta(minutes=2)
    persisted_report = {
        "checked_at": persisted_checked_at.isoformat(),
        "status": "blocked",
        "can_resume_paper": False,
        "blockers": [
            {
                "code": "okx_authoritative_sync_not_clean",
                "severity": "blocking",
                "message": "Old OKX difference.",
            }
        ],
        "warnings": [],
        "summary": {"okx_issue_count": 1},
    }
    live_report = {
        "status": "ready",
        "read_only": True,
        "audit_only": True,
        "mutates_database": False,
        "starts_trading_service": False,
        "submits_orders": False,
        "changes_model_routing": False,
        "can_resume_paper": True,
        "requires_operator_start": True,
        "blockers": [],
        "warnings": [],
        "summary": {
            "okx_issue_count": 0,
            "model_server_runtime_ready": True,
            "phase3_quant_api_available": True,
        },
    }

    class FakePhase3PaperResumePreflightService:
        calls = 0

        def __init__(self, *, model_server_timeout_seconds: int, **_kwargs: Any) -> None:
            assert model_server_timeout_seconds == (
                system_audit.PHASE3_MODEL_SERVER_READINESS_TIMEOUT_SECONDS
            )

        async def report(self) -> dict[str, Any]:
            type(self).calls += 1
            return dict(live_report)

    monkeypatch.setattr(
        system_audit,
        "_read_latest_phase3_report",
        lambda _relative_path: dict(persisted_report),
    )
    monkeypatch.setattr(
        system_audit,
        "_load_okx_daily_reconciliation_report_summary",
        lambda: {
            "available": True,
            "generated_at": (persisted_checked_at + timedelta(seconds=30)).isoformat(),
            "status": "ok",
            "stale": False,
        },
    )
    monkeypatch.setattr(
        system_audit,
        "Phase3PaperResumePreflightService",
        FakePhase3PaperResumePreflightService,
    )

    card = await system_audit._phase3_paper_resume_preflight_audit()

    assert FakePhase3PaperResumePreflightService.calls == 1
    assert card["status"] == "ok"
    assert card["details"]["report_source"] == "live_probe"
    assert card["details"]["report_refresh_reason"] == ("okx_reconciliation_newer_than_preflight")
    assert card["details"]["effective_blockers"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("live_blocked", [False, True])
async def test_phase3_preflight_rechecks_model_blocker_after_new_readiness(
    monkeypatch: pytest.MonkeyPatch,
    live_blocked: bool,
) -> None:
    checked_at = datetime.now(UTC) - timedelta(minutes=2)
    blocker = {"code": "phase3_model_server_runtime_not_ready"}
    persisted = {
        "checked_at": checked_at.isoformat(),
        "status": "blocked",
        "can_resume_paper": False,
        "blockers": [blocker],
    }
    calls = []

    class PreflightService:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def report(self) -> dict[str, Any]:
            calls.append(True)
            return {
                "status": "blocked" if live_blocked else "ready",
                "can_resume_paper": not live_blocked,
                "blockers": [blocker] if live_blocked else [],
            }

    monkeypatch.setattr(
        system_audit,
        "_read_latest_phase3_report",
        lambda _path: persisted,
    )
    monkeypatch.setattr(
        system_audit,
        "_load_phase3_model_server_readiness_latest_report",
        lambda: {
            "checked_at": (checked_at + timedelta(seconds=30)).isoformat(),
            "status": "ready",
            "runtime_ready": True,
        },
    )
    monkeypatch.setattr(system_audit, "Phase3PaperResumePreflightService", PreflightService)

    card = await system_audit._phase3_paper_resume_preflight_audit()

    assert calls == [True]
    assert card["status"] == ("critical" if live_blocked else "ok")
    assert card["details"]["report_refresh_reason"] == "model_readiness_newer_than_preflight"
    assert card["details"]["effective_blockers"] == ([blocker] if live_blocked else [])


@pytest.mark.parametrize(
    "age_seconds, expected",
    [(60, (False, None)), (301, (True, "model_blocker_snapshot_older_than_live_probe_window"))],
)
def test_phase3_preflight_model_blocker_cache_has_short_retry_window(
    monkeypatch: pytest.MonkeyPatch,
    age_seconds: int,
    expected: tuple,
) -> None:
    monkeypatch.setattr(
        system_audit,
        "_load_phase3_model_server_readiness_latest_report",
        lambda: {},
    )
    result = system_audit._phase3_preflight_needs_live_refresh(
        {
            "checked_at": (datetime.now(UTC) - timedelta(seconds=age_seconds)).isoformat(),
            "blockers": [{"code": "phase3_model_server_go_live_blocked"}],
        },
        report_age_seconds=age_seconds,
    )
    assert result == expected


@pytest.mark.asyncio
async def test_phase3_paper_resume_preflight_audit_is_consumed_after_paper_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePhase3PaperResumePreflightService:
        def __init__(self, *, model_server_timeout_seconds: int, **_kwargs: Any) -> None:
            assert model_server_timeout_seconds == (
                system_audit.PHASE3_MODEL_SERVER_READINESS_TIMEOUT_SECONDS
            )

        async def report(self) -> dict[str, Any]:
            return {
                "status": "blocked",
                "read_only": True,
                "audit_only": True,
                "mutates_database": False,
                "starts_trading_service": False,
                "submits_orders": False,
                "changes_model_routing": False,
                "can_resume_paper": False,
                "requires_operator_start": True,
                "blockers": [
                    {
                        "code": "paper_trading_already_active",
                        "severity": "blocking",
                        "message": "Preflight was already consumed.",
                    },
                    {
                        "code": "okx_authoritative_pull_unavailable",
                        "severity": "blocking",
                        "message": "Observation owns current OKX checks after resume.",
                    },
                ],
                "warnings": [],
                "summary": {
                    "okx_issue_count": 0,
                    "model_server_runtime_ready": True,
                    "phase3_quant_api_available": True,
                },
                "inputs": {
                    "platform_server": {
                        "services": [
                            {"name": "bb-paper-trading.service", "active": True},
                        ]
                    }
                },
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3PaperResumePreflightService",
        FakePhase3PaperResumePreflightService,
    )

    card = await system_audit._phase3_paper_resume_preflight_audit()
    state, _label = system_audit._issue_ledger_state(card, cards_by_key={card["key"]: card})

    assert card["status"] == "ok"
    assert card["details"]["consumed_after_resume"] is True
    assert card["details"]["observing"] is False
    assert len(card["details"]["consumed_blockers"]) == 2
    assert card["details"]["effective_blockers"] == []
    assert state == "fixed"


@pytest.mark.asyncio
async def test_phase3_paper_resume_preflight_warning_is_observing_after_paper_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePhase3PaperResumePreflightService:
        def __init__(self, *, model_server_timeout_seconds: int, **_kwargs: Any) -> None:
            assert model_server_timeout_seconds == (
                system_audit.PHASE3_MODEL_SERVER_READINESS_TIMEOUT_SECONDS
            )

        async def report(self) -> dict[str, Any]:
            return {
                "status": "blocked",
                "read_only": True,
                "audit_only": True,
                "mutates_database": False,
                "starts_trading_service": False,
                "submits_orders": False,
                "changes_model_routing": False,
                "can_resume_paper": False,
                "requires_operator_start": True,
                "blockers": [
                    {
                        "code": "paper_trading_already_active",
                        "severity": "blocking",
                        "message": "Preflight was already consumed.",
                    },
                ],
                "warnings": [
                    {
                        "code": "okx_authoritative_sync_historical_differences_quarantined",
                        "severity": "warning",
                        "message": "Historical facts remain quarantined.",
                    }
                ],
                "summary": {
                    "okx_issue_count": 1,
                    "model_server_runtime_ready": True,
                    "phase3_quant_api_available": True,
                },
                "inputs": {
                    "platform_server": {
                        "services": [
                            {"name": "bb-paper-trading.service", "active": True},
                        ]
                    }
                },
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3PaperResumePreflightService",
        FakePhase3PaperResumePreflightService,
    )

    card = await system_audit._phase3_paper_resume_preflight_audit()
    state, _label = system_audit._issue_ledger_state(
        card,
        cards_by_key={card["key"]: card},
    )

    assert card["status"] == "warning"
    assert card["details"]["consumed_after_resume"] is True
    assert card["details"]["effective_blockers"] == []
    assert card["details"]["observing"] is True
    assert state == "observing"


@pytest.mark.asyncio
async def test_phase3_paper_resume_observation_audit_waits_for_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePhase3PaperResumeObservationService:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def report(self) -> dict[str, Any]:
            return {
                "status": "waiting_for_resume",
                "read_only": True,
                "audit_only": True,
                "starts_trading_service": False,
                "submits_orders": False,
                "paper_active": False,
                "blockers": [],
                "warnings": [{"code": "paper_trading_not_active"}],
                "summary": {
                    "created_shadow_count": 0,
                    "completed_shadow_count": 0,
                    "specialist_eligible_shadow_count": 0,
                },
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3PaperResumeObservationService",
        FakePhase3PaperResumeObservationService,
    )
    monkeypatch.setattr(system_audit, "_read_latest_phase3_report", lambda _path: {})

    card = await system_audit._phase3_paper_resume_observation_audit()
    state, _label = system_audit._issue_ledger_state(card, cards_by_key={card["key"]: card})

    assert card["key"] == "phase3_paper_resume_observation"
    assert card["status"] == "warning"
    assert card["details"]["observing"] is True
    assert card["details"]["starts_trading_service"] is False
    assert card["details"]["submits_orders"] is False
    assert card["evidence"][0]["value"] is False
    assert state == "observing"


@pytest.mark.asyncio
async def test_phase3_paper_resume_observation_audit_reports_healthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePhase3PaperResumeObservationService:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def report(self) -> dict[str, Any]:
            return {
                "status": "healthy",
                "read_only": True,
                "audit_only": True,
                "starts_trading_service": False,
                "submits_orders": False,
                "paper_active": True,
                "blockers": [],
                "warnings": [],
                "summary": {
                    "created_shadow_count": 12,
                    "completed_shadow_count": 3,
                    "specialist_eligible_shadow_count": 2,
                },
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3PaperResumeObservationService",
        FakePhase3PaperResumeObservationService,
    )
    monkeypatch.setattr(system_audit, "_read_latest_phase3_report", lambda _path: {})

    card = await system_audit._phase3_paper_resume_observation_audit()

    assert card["status"] == "ok"
    assert card["details"]["paper_active"] is True
    assert card["details"]["observing"] is False
    assert card["evidence"][3]["value"] == 12


@pytest.mark.asyncio
async def test_phase3_paper_resume_observation_audit_reuses_fresh_timer_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked_at = datetime.now(UTC) - timedelta(minutes=2)
    persisted = {
        "checked_at": checked_at.isoformat(),
        "status": "healthy",
        "read_only": True,
        "audit_only": True,
        "starts_trading_service": False,
        "submits_orders": False,
        "paper_active": True,
        "blockers": [],
        "warnings": [],
        "summary": {
            "created_shadow_count": 12,
            "completed_shadow_count": 3,
            "specialist_eligible_shadow_count": 2,
        },
    }

    monkeypatch.setattr(
        system_audit,
        "_read_latest_phase3_report",
        lambda _path: dict(persisted),
    )

    class UnexpectedLiveProbe:
        def __init__(self, **_kwargs: Any) -> None:
            raise AssertionError("fresh timer report must not trigger a live probe")

    monkeypatch.setattr(
        system_audit,
        "Phase3PaperResumeObservationService",
        UnexpectedLiveProbe,
    )

    card = await system_audit._phase3_paper_resume_observation_audit()

    assert card["status"] == "ok"
    assert card["details"]["report_source"] == "persisted_timer"
    assert card["details"]["report_age_seconds"] >= 0


@pytest.mark.asyncio
async def test_phase3_paper_resume_observation_audit_force_live_bypasses_timer_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked_at = datetime.now(UTC) - timedelta(minutes=2)
    persisted = {
        "checked_at": checked_at.isoformat(),
        "status": "critical",
        "read_only": True,
        "audit_only": True,
        "starts_trading_service": False,
        "submits_orders": False,
        "paper_active": True,
        "blockers": [{"code": "stale_old_observation"}],
        "warnings": [],
        "summary": {},
    }

    monkeypatch.setattr(
        system_audit,
        "_read_latest_phase3_report",
        lambda _path: dict(persisted),
    )

    class FreshLiveProbe:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def report(self) -> dict[str, Any]:
            return {
                "status": "healthy",
                "read_only": True,
                "audit_only": True,
                "starts_trading_service": False,
                "submits_orders": False,
                "paper_active": True,
                "blockers": [],
                "warnings": [],
                "summary": {},
            }

    monkeypatch.setattr(
        system_audit,
        "Phase3PaperResumeObservationService",
        FreshLiveProbe,
    )

    card = await system_audit._phase3_paper_resume_observation_audit(force_live=True)

    assert card["status"] == "ok"
    assert card["details"]["report_source"] == "live_probe"
    assert card["details"]["report_refresh_reason"] == "explicit_fresh_system_audit"


@pytest.mark.asyncio
async def test_model_training_runtime_probe_rechecks_transient_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        return {
            "status": "ok",
            "training": {
                "local_ai_tools": {
                    "available": True,
                    "status": "ready",
                    "shadow_sample_count": 73081,
                    "trade_sample_count": 406,
                    "training_policy": "current_training_epoch_only",
                    "pre_epoch_data_training_allowed": False,
                },
                "governance": {"status": "ok"},
            },
            "sources": [],
        }

    calls = 0

    async def transient_runtime_status() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "ai_models": [{"model": "phase3-decision", "available": False}],
                "local_ai_tools": {"available": False, "configured": True},
            }
        return {
            "ai_models": [{"model": "phase3-decision", "available": True}],
            "local_ai_tools": {"available": True, "configured": True},
        }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", transient_runtime_status)
    monkeypatch.setattr(
        system_audit,
        "_specialist_shadow_latest_report",
        lambda: {
            "available": True,
            "completed_count": 1,
            "eligible_shadow_count": 1,
            "model_count": 1,
            "summary": {"promotion_ready_count": 0, "blocked_count": 1},
            "models": [],
        },
    )
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(monkeypatch)

    card = await system_audit._model_training_audit()

    assert calls == 2
    assert card["status"] == "ok"
    assert card["details"]["runtime_probe"]["status"] == "ok"
    assert card["details"]["runtime_probe_attempts"] == 2
    assert card["details"]["runtime_probe_retried"] is True


@pytest.mark.asyncio
async def test_model_training_audit_does_not_run_full_self_check(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        return {
            "training": {
                "local_ai_tools": {
                    "available": True,
                    "status": "ready",
                    "shadow_sample_count": 123,
                    "trade_sample_count": 7,
                    "text_sentiment_sample_count": 11,
                    "training_mode": "walk_forward",
                    "model_stage": "canary",
                    "promotion_flow": "candidate_to_shadow_to_canary_to_active",
                    "trained_models_available": True,
                    "trained_at": "2026-07-09T05:00:00+00:00",
                    "promotion_recommendation": {
                        "recommended_stage": "canary",
                        "live_ml_ready": False,
                    },
                    "models": {"profit": "ExtraTreesRegressor"},
                },
                "governance": {"status": "clean"},
            },
            "sources": [],
        }

    async def fake_runtime_status() -> dict[str, Any]:
        return {
            "ai_models": [
                {
                    "model": "qwen3.8-27b",
                    "available": True,
                    "endpoint_ok": True,
                    "model_available": True,
                    "latency_ms": 12,
                }
            ],
            "local_ai_tools": {"available": True, "api_base": "http://127.0.0.1:18001"},
        }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", fake_runtime_status)
    _patch_artifact_retirement_audit(monkeypatch)
    _patch_specialist_shadow_report_path(
        monkeypatch,
        tmp_path,
        {
            "available": True,
            "generated_at": "2026-06-27T00:00:00+00:00",
            "completed_count": 20,
            "eligible_shadow_count": 12,
            "model_count": 1,
            "promotion_flow": "candidate_to_shadow_to_canary_to_active",
            "summary": {"promotion_ready_count": 0, "blocked_count": 1},
            "models": [
                {
                    "tool": "time_series_prediction",
                    "model": "timesfm_shadow_challenger",
                    "actual_inference_count": 12,
                    "promotion_ready": False,
                    "promotion_blockers": ["specialist_shadow_sample_floor_not_met"],
                }
            ],
        },
    )

    _patch_historical_trade_fact_audit(
        monkeypatch,
        report={
            "status": "dirty",
            "read_only": True,
            "audit_only": True,
            "cleanup_mode": "quarantine_not_delete",
            "training_policy": "current_training_epoch_only",
            "checked_closed_positions": 9,
            "trainable_closed_positions": 7,
            "quarantined_closed_positions": 2,
            "can_delete_history": False,
            "can_apply_repair": False,
        },
    )

    card = await system_audit._model_training_audit()

    assert not hasattr(system_audit, "system_self_check")
    assert card["status"] == "ok"
    assert card["details"]["runtime_probe"]["status"] == "ok"
    assert card["details"]["phase3_training_governance"]["training_mode"] == "walk_forward"
    assert card["details"]["phase3_training_governance"]["model_stage"] == "canary"
    assert card["details"]["phase3_training_governance"]["live_ml_ready"] is False
    assert card["details"]["local_ai_tools"]["models"]["profit"] == "ExtraTreesRegressor"
    assert (
        card["details"]["local_ai_tools"]["promotion_recommendation"]["recommended_stage"]
        == "canary"
    )
    specialist = card["details"]["specialist_shadow_evaluation"]
    assert specialist["available"] is True
    assert specialist["eligible_shadow_count"] == 12
    assert specialist["models"][0]["model"] == "timesfm_shadow_challenger"
    health = card["details"]["training_health_summary"]
    assert health["policy"] == "distinguish_project_training_from_pretrained_or_alias_models"
    assert health["status_counts"]["trained_canary_ready"] == 1
    assert health["status_counts"]["shadow_inference_evaluated_not_promoted"] == 1
    assert health["items"][0]["kind"] == "project_trained_bundle"
    assert health["items"][1]["kind"] == "specialist_shadow_evidence_source"
    assert card["evidence"][-1]["value"] == 12
    historical = card["details"]["historical_trade_fact_audit"]
    assert historical["training_policy"] == "current_training_epoch_only"
    assert historical["cleanup_mode"] == "quarantine_not_delete"
    assert historical["quarantined_closed_positions"] == 2
    assert historical["can_delete_history"] is False
    assert historical["can_apply_repair"] is False
    readiness = card["details"]["phase3_rebuild_readiness"]
    assert readiness["read_only"] is True
    assert readiness["writes_artifacts"] is False
    assert readiness["can_persist_artifact"] is False
    assert readiness["target_artifacts"]["local_ai_tools"]["target_stage"] == "shadow"


@pytest.mark.asyncio
async def test_model_training_audit_skips_duplicate_feature_coverage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    calls: list[bool] = []

    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        calls.append(include_feature_coverage)
        return {
            "training": {
                "local_ai_tools": {
                    "available": True,
                    "status": "ready",
                    "shadow_sample_count": 123,
                    "trade_sample_count": 7,
                    "text_sentiment_sample_count": 11,
                },
                "governance": {"status": "clean"},
            },
            "sources": [],
        }

    async def fake_runtime_status() -> dict[str, Any]:
        return {
            "ai_models": [],
            "local_ai_tools": {"available": True, "api_base": "http://127.0.0.1:18001"},
        }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", fake_runtime_status)
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(monkeypatch)
    _patch_specialist_shadow_report_path(
        monkeypatch,
        tmp_path,
        {
            "available": True,
            "completed_count": 0,
            "eligible_shadow_count": 0,
            "model_count": 0,
            "summary": {"promotion_ready_count": 0, "blocked_count": 0},
            "models": [],
        },
    )

    card = await system_audit._model_training_audit()

    assert calls == [False]
    assert card["status"] == "ok"


@pytest.mark.asyncio
async def test_model_training_audit_surfaces_missing_specialist_shadow_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        return {
            "training": {
                "local_ai_tools": {
                    "available": True,
                    "status": "ready",
                    "shadow_sample_count": 123,
                    "trade_sample_count": 7,
                    "text_sentiment_sample_count": 11,
                },
                "governance": {"status": "clean"},
            },
            "sources": [],
        }

    async def fake_runtime_status() -> dict[str, Any]:
        return {
            "ai_models": [],
            "local_ai_tools": {"available": True, "api_base": "http://127.0.0.1:18001"},
        }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", fake_runtime_status)
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(monkeypatch)
    _patch_specialist_shadow_report_path(monkeypatch, tmp_path, None)

    card = await system_audit._model_training_audit()

    assert card["status"] == "warning"
    specialist = card["details"]["specialist_shadow_evaluation"]
    assert specialist["available"] is False
    assert specialist["reason"] == "specialist_shadow_evaluation_report_missing"
    assert "live_mutation" not in specialist


@pytest.mark.asyncio
async def test_model_training_audit_reports_retired_artifacts_as_rebuild_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        assert include_feature_coverage is False
        return {
            "training": {
                "local_ai_tools": {
                    "available": True,
                    "status": "ready",
                    "shadow_sample_count": 123,
                    "trade_sample_count": 7,
                    "text_sentiment_sample_count": 11,
                },
                "governance": {"status": "clean"},
            },
            "sources": [],
        }

    async def fake_runtime_status() -> dict[str, Any]:
        return {
            "ai_models": [{"model": "qwen3.8-27b", "available": True}],
            "local_ai_tools": {"available": True, "api_base": "http://127.0.0.1:18001"},
        }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", fake_runtime_status)
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(
        monkeypatch,
        report={
            "status": "retired_required",
            "read_only": True,
            "audit_only": True,
            "raw_artifacts_preserved": True,
            "can_delete_artifacts": False,
            "training_policy": "current_training_epoch_only",
            "artifact_count": 2,
            "phase3_compatible_count": 0,
            "retired_or_untrusted_count": 2,
            "status_counts": {"retired_legacy": 2},
            "retired_or_untrusted_samples": [
                {
                    "relative_path": "ml_signal/winrate_model.joblib",
                    "classification": "retired_legacy",
                    "preserved": True,
                    "can_influence_live": False,
                }
            ],
        },
    )

    card = await system_audit._model_training_audit()
    ledger = system_audit._issue_ledger_from_cards([card])

    assert card["status"] == "warning"
    assert card["details"]["hard_failure"] is False
    assert card["details"]["observing"] is True
    artifact_report = card["details"]["artifact_retirement_audit"]
    assert artifact_report["status"] == "retired_required"
    assert artifact_report["can_delete_artifacts"] is False
    assert artifact_report["retired_or_untrusted_count"] == 2
    readiness = card["details"]["phase3_rebuild_readiness"]
    assert readiness["read_only"] is True
    assert readiness["can_persist_artifact"] is False
    assert "live_mutation" not in readiness
    assert "unresolved_or_untrusted_artifacts_block_rebuild" in readiness["blockers"]
    assert any(item["label"] == "Rebuild gate" for item in card["evidence"])
    assert any(
        item["label"] == "Retired artifact" and item["value"] == 2 for item in card["evidence"]
    )
    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}


@pytest.mark.asyncio
async def test_model_training_audit_runs_independent_reports_concurrently(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import asyncio

    active_db_reports = 0
    max_active_db_reports = 0
    events: list[str] = []

    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        nonlocal active_db_reports, max_active_db_reports
        assert include_feature_coverage is False
        active_db_reports += 1
        max_active_db_reports = max(max_active_db_reports, active_db_reports)
        events.append("start:data_collection")
        await asyncio.sleep(0)
        events.append("end:data_collection")
        active_db_reports -= 1
        return {
            "training": {
                "local_ai_tools": {
                    "available": True,
                    "status": "ready",
                    "shadow_sample_count": 123,
                    "trade_sample_count": 7,
                    "text_sentiment_sample_count": 11,
                },
                "governance": {"status": "clean"},
            },
            "sources": [],
        }

    async def fake_runtime_status() -> dict[str, Any]:
        await asyncio.sleep(0)
        return {
            "ai_models": [],
            "local_ai_tools": {"available": True, "api_base": "http://127.0.0.1:18001"},
        }

    class FakeHistoricalTradeFactAuditService:
        def __init__(self, *, lookback_days: int, limit: int) -> None:
            assert lookback_days == system_audit.HISTORICAL_TRADE_FACT_AUDIT_DAYS
            assert limit == system_audit.HISTORICAL_TRADE_FACT_AUDIT_LIMIT

        async def report(self) -> dict[str, Any]:
            nonlocal active_db_reports, max_active_db_reports
            active_db_reports += 1
            max_active_db_reports = max(max_active_db_reports, active_db_reports)
            events.append("start:historical_trade_facts")
            await asyncio.sleep(0)
            events.append("end:historical_trade_facts")
            active_db_reports -= 1
            return {
                "status": "clean",
                "read_only": True,
                "audit_only": True,
                "cleanup_mode": "quarantine_not_delete",
                "training_policy": "current_training_epoch_only",
                "checked_closed_positions": 0,
                "trainable_closed_positions": 0,
                "quarantined_closed_positions": 0,
                "can_delete_history": False,
                "can_apply_repair": False,
            }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", fake_runtime_status)
    monkeypatch.setattr(
        system_audit,
        "HistoricalTradeFactAuditService",
        FakeHistoricalTradeFactAuditService,
    )
    _patch_artifact_retirement_audit(monkeypatch)
    _patch_specialist_shadow_report_path(
        monkeypatch,
        tmp_path,
        {
            "available": True,
            "completed_count": 0,
            "eligible_shadow_count": 0,
            "model_count": 0,
            "summary": {"promotion_ready_count": 0, "blocked_count": 0},
            "models": [],
        },
    )

    card = await system_audit._model_training_audit()

    assert card["status"] == "ok"
    assert max_active_db_reports == 2
    assert set(events) == {
        "start:data_collection",
        "end:data_collection",
        "start:historical_trade_facts",
        "end:historical_trade_facts",
    }


@pytest.mark.asyncio
async def test_model_expert_health_audit_reports_read_only_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    class FakeModelExpertHealthService:
        async def report(self, *, hours: int = 72, limit: int = 1000) -> dict[str, Any]:
            calls.append((hours, limit))
            return {
                "audit_only": True,
                "live_weight_mutation": False,
                "summary": {
                    "components": 3,
                    "recommended_state_counts": {
                        "observation_only": 3,
                    },
                },
                "components": {
                    "trend_expert": {
                        "recommended_state": "observation_only",
                        "state_reasons": ["production_permission_false"],
                        "stability": {"json_error_rate": 0.0, "no_return_rate": 0.0},
                    },
                    "risk_expert": {
                        "recommended_state": "observation_only",
                        "state_reasons": ["production_permission_false"],
                        "stability": {"json_error_rate": 0.6, "no_return_rate": 0.6},
                    },
                },
            }

    monkeypatch.setattr(
        system_audit,
        "ModelExpertHealthService",
        lambda: FakeModelExpertHealthService(),
    )

    card = await system_audit._model_expert_health_audit()

    assert calls == [(system_audit.MODEL_EXPERT_AUDIT_HOURS, system_audit.MODEL_EXPERT_AUDIT_LIMIT)]
    assert card["key"] == "model_expert_health"
    assert card["status"] == "ok"
    assert card["details"]["audit_only"] is True
    assert card["details"]["live_weight_mutation"] is False
    assert card["details"]["recommended_state_counts"]["observation_only"] == 3
    assert card["details"]["top_components"] == []
    assert any(item["label"] == "仅观察" for item in card["evidence"])


@pytest.mark.asyncio
async def test_model_expert_health_status_endpoint_is_read_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeModelExpertHealthService:
        async def report(self, *, hours: int = 72, limit: int = 1200) -> dict[str, Any]:
            return {
                "audit_only": False,
                "live_weight_mutation": True,
                "windows_hours": [24, 72],
                "summary": {"components": 1},
                "components": {"trend_expert": {"recommended_state": "legacy_keep"}},
            }

    monkeypatch.setattr(
        system_audit,
        "ModelExpertHealthService",
        lambda: FakeModelExpertHealthService(),
    )

    report = await system_audit.model_expert_health_status(hours=24, limit=200)

    assert report["audit_only"] is True
    assert report["live_weight_mutation"] is False
    assert report["components"]["trend_expert"]["recommended_state"] == "observation_only"
    assert report["components"]["trend_expert"]["production_permission"] is False


@pytest.mark.asyncio
async def test_model_expert_competition_audit_never_allows_live_weight_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    class FakeModelExpertCompetitionService:
        async def report(self, *, hours: int = 72, limit: int = 1200) -> dict[str, Any]:
            calls.append((hours, limit))
            return {
                "audit_only": True,
                "live_weight_mutation": False,
                "can_apply_live_weight": False,
                "baseline": {"sample_count": 12, "net_pnl_pct": -0.3},
                "layers": {
                    "offline_replay": {"baseline_available": True, "sample_count": 12},
                    "shadow_competition": {"available": True, "sample_count": 8},
                    "sim_ab": {"available": False, "sample_count": 0},
                },
                "blocking_reasons": [],
                "competitors": {
                    "trend_expert": {
                        "recommended_weight_action": "observation_only",
                        "baseline_delta": {"net_pnl_pct": 0.8},
                        "can_apply_live_weight": True,
                    },
                    "risk_expert": {
                        "recommended_weight_action": "observation_only",
                        "baseline_delta": {"net_pnl_pct": -0.5},
                        "can_apply_live_weight": False,
                    },
                },
            }

    monkeypatch.setattr(
        system_audit,
        "ModelExpertCompetitionService",
        lambda: FakeModelExpertCompetitionService(),
    )

    card = await system_audit._model_expert_competition_audit()
    endpoint_report = await system_audit.model_expert_competition_status(hours=24, limit=200)

    assert calls == [
        (system_audit.MODEL_EXPERT_AUDIT_HOURS, system_audit.MODEL_EXPERT_AUDIT_LIMIT),
        (24, 200),
    ]
    assert card["key"] == "model_expert_competition"
    assert card["status"] == "ok"
    assert card["details"]["can_apply_live_weight"] is False
    assert card["details"]["live_weight_mutation"] is False
    assert card["details"]["recommended_weight_action_counts"]["observation_only"] == 2
    assert card["details"]["top_competitors"][0]["can_apply_live_weight"] is False
    assert endpoint_report["audit_only"] is True
    assert endpoint_report["live_weight_mutation"] is False
    assert endpoint_report["can_apply_live_weight"] is False


@pytest.mark.asyncio
async def test_high_risk_review_audit_and_endpoint_force_read_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    class FakeHighRiskReviewAuditService:
        async def report(self, *, hours: int = 72, limit: int = 1200) -> dict[str, Any]:
            calls.append((hours, limit))
            return {
                "audit_only": False,
                "read_only": False,
                "live_entry_mutation": True,
                "can_bypass_risk_controls": True,
                "can_force_open": True,
                "entry_decision_count": 6,
                "review_payload_count": 3,
                "hard_review_required_count": 2,
                "blocked_count": 1,
                "executed_without_required_review_count": 1,
                "status_counts": {"pending": 1},
                "trigger_counts": {"triggered": 2},
                "approved_counts": {"approved_false": 1},
                "reason_counts": {"large_position": 1},
                "samples": [{"id": 9, "symbol": "BTC/USDT", "can_force_open": True}],
                "policy": {"hard_review_must_approve_before_execution": False},
            }

    monkeypatch.setattr(
        system_audit,
        "HighRiskReviewAuditService",
        lambda: FakeHighRiskReviewAuditService(),
    )

    card = await system_audit._high_risk_review_audit()
    endpoint_report = await system_audit.high_risk_review_audit_status(hours=24, limit=200)

    assert calls == [
        (system_audit.MODEL_EXPERT_AUDIT_HOURS, system_audit.MODEL_EXPERT_AUDIT_LIMIT),
        (24, 200),
    ]
    assert card["key"] == "high_risk_review_audit"
    assert card["status"] == "critical"
    assert card["details"]["audit_only"] is True
    assert card["details"]["read_only"] is True
    assert card["details"]["live_entry_mutation"] is False
    assert card["details"]["can_bypass_risk_controls"] is False
    assert card["details"]["can_force_open"] is False
    assert card["details"]["summary"]["executed_without_required_review_count"] == 1
    assert endpoint_report["audit_only"] is True
    assert endpoint_report["read_only"] is True
    assert endpoint_report["live_entry_mutation"] is False
    assert endpoint_report["can_bypass_risk_controls"] is False
    assert endpoint_report["can_force_open"] is False
    assert endpoint_report["hard_review_must_approve_before_execution"] is True
    assert endpoint_report["samples"][0]["can_force_open"] is False


@pytest.mark.asyncio
async def test_strong_opportunity_audit_and_endpoint_force_read_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    class FakeStrongOpportunityService:
        def __init__(self, *, lookback_hours: int = 24, limit: int = 500) -> None:
            calls.append((lookback_hours, limit))

        async def report(self) -> dict[str, Any]:
            return {
                "audit_only": False,
                "live_entry_mutation": True,
                "live_sizing_mutation": True,
                "can_bypass_risk_controls": True,
                "can_force_open": True,
                "can_apply_live_sizing": True,
                "lookback_hours": 24,
                "checked_decisions": 9,
                "entry_decisions": 6,
                "strong_candidate_count": 0,
                "executed_strong_candidate_count": 0,
                "near_miss_count": 2,
                "blocker_counts": {"expected_net_below_strong_threshold": 2},
                "evidence_tier_counts": {"small": 2},
                "side_counts": {"short": 2},
                "thresholds": {"min_expected_net_pct": 0.8},
                "strong_candidates": [
                    {
                        "symbol": "BTC/USDT",
                        "can_bypass_risk_controls": True,
                        "can_force_open": True,
                        "can_apply_live_sizing": True,
                    }
                ],
                "near_misses": [
                    {
                        "symbol": "ETH/USDT",
                        "can_bypass_risk_controls": True,
                        "can_force_open": True,
                        "can_apply_live_sizing": True,
                    }
                ],
            }

    monkeypatch.setattr(system_audit, "StrongOpportunityService", FakeStrongOpportunityService)

    card = await system_audit._strong_opportunity_audit()
    endpoint_report = await system_audit.strong_opportunity_status(hours=12, limit=120)

    assert calls == [(24, 500), (12, 120)]
    assert card["key"] == "strong_opportunity"
    assert card["status"] == "warning"
    assert card["details"]["audit_only"] is True
    assert card["details"]["live_entry_mutation"] is False
    assert card["details"]["live_sizing_mutation"] is False
    assert card["details"]["can_bypass_risk_controls"] is False
    assert card["details"]["can_force_open"] is False
    assert card["details"]["can_apply_live_sizing"] is False
    assert card["details"]["near_misses"][0]["can_apply_live_sizing"] is False
    assert endpoint_report["audit_only"] is True
    assert endpoint_report["live_entry_mutation"] is False
    assert endpoint_report["live_sizing_mutation"] is False
    assert endpoint_report["can_bypass_risk_controls"] is False
    assert endpoint_report["can_force_open"] is False
    assert endpoint_report["can_apply_live_sizing"] is False
    assert endpoint_report["near_misses"][0]["can_force_open"] is False


@pytest.mark.asyncio
async def test_strategy_signal_root_cause_audit_forces_read_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    class FakeStrategySignalRootCauseAuditService:
        def __init__(self, *, lookback_hours: int = 24, limit: int = 500) -> None:
            calls.append((lookback_hours, limit))

        async def report(self) -> dict[str, Any]:
            return {
                "status": "warning",
                "summary": "Signal blockers found.",
                "audit_only": False,
                "read_only": False,
                "live_entry_mutation": True,
                "live_sizing_mutation": True,
                "live_leverage_mutation": True,
                "can_force_open": True,
                "can_override_thresholds": True,
                "can_change_ml_readiness": True,
                "can_bypass_risk_controls": True,
                "entry_decision_count": 25,
                "high_quality_entry_count": 0,
                "ml": {"usable_rate": 0.0},
                "server_profit": {"negative_or_opposite_count": 20},
                "shadow_missed_opportunity": {"missed_count": 30},
                "root_causes": [
                    {
                        "code": "ml_not_contributing",
                        "can_force_open": True,
                        "can_override_thresholds": True,
                        "can_change_ml_readiness": True,
                        "can_bypass_risk_controls": True,
                    }
                ],
                "next_actions": ["Fix ML readiness first."],
            }

    monkeypatch.setattr(
        system_audit,
        "StrategySignalRootCauseAuditService",
        FakeStrategySignalRootCauseAuditService,
    )

    card = await system_audit._strategy_signal_root_cause_audit()

    assert calls == [(24, 500)]
    assert card["key"] == "strategy_signal_root_cause"
    assert card["status"] == "warning"
    assert card["details"]["audit_only"] is True
    assert card["details"]["read_only"] is True
    assert card["details"]["live_entry_mutation"] is False
    assert card["details"]["live_sizing_mutation"] is False
    assert card["details"]["live_leverage_mutation"] is False
    assert card["details"]["can_force_open"] is False
    assert card["details"]["can_override_thresholds"] is False
    assert card["details"]["can_change_ml_readiness"] is False
    assert card["details"]["can_bypass_risk_controls"] is False
    assert card["details"]["root_causes"][0]["can_force_open"] is False
    assert card["details"]["root_causes"][0]["can_override_thresholds"] is False
    assert card["evidence"][0] == {"label": "开仓候选", "value": 25}
    assert card["evidence"][-1] == {"label": "根因数", "value": 1}


def test_okx_integrity_authoritative_timeout_is_observing_when_runtime_sync_is_healthy() -> None:
    card = {
        "key": "okx_trade_fact_integrity",
        "title": "OKX/本地交易事实一致性",
        "status": "warning",
        "summary": "OKX authoritative pull timed out, but runtime sync is healthy.",
        "details": {
            "issue_count": 0,
            "critical_count": 0,
            "warning_count": 0,
            "severity_counts": {},
            "position_fact_link_repair": {"candidate_link_count": 0},
            "okx_authoritative_sync": {
                "okx_pull_available": False,
                "manual_review_count": 0,
                "repairable_count": 0,
                "severity_counts": {},
            },
            "runtime_okx_entry_gate": {
                "entry_blocked": False,
                "sync_status": "ok",
                "last_requires_attention_count": 0,
            },
        },
    }

    ledger = system_audit._issue_ledger_from_cards([card])

    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert ledger["observing"][0]["key"] == "okx_trade_fact_integrity"


@pytest.mark.asyncio
async def test_crypto_feature_coverage_audit_and_endpoint_force_read_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeCryptoFeatureCoverageService:
        async def report(self, *, hours: int = 24, limit: int = 1000) -> dict[str, Any]:
            return {
                "audit_only": False,
                "live_signal_mutation": True,
                "can_missing_features_drive_live_entry": True,
                "feature_defaults_are_neutral": False,
                "status": "warning",
                "features": [
                    {
                        "key": "funding_rate",
                        "status": "missing",
                        "live_entry_influence": "eligible",
                        "reasons": ["default_zero_without_presence_flag"],
                    }
                ],
                "missing_features": ["funding_rate"],
                "stale_features": [],
                "neutralized_features": ["funding_rate"],
                "symbols_observed": ["BTC/USDT"],
                "feature_contribution_policy": {"missing_feature_policy": "unsafe"},
            }

    monkeypatch.setattr(
        system_audit,
        "CryptoFeatureCoverageService",
        lambda: FakeCryptoFeatureCoverageService(),
    )

    card = await system_audit._crypto_feature_coverage_audit()
    endpoint_report = await system_audit.crypto_feature_coverage_status(hours=12, limit=200)

    assert card["key"] == "crypto_feature_coverage"
    assert card["status"] == "warning"
    assert card["details"]["audit_only"] is True
    assert card["details"]["live_signal_mutation"] is False
    assert card["details"]["can_missing_features_drive_live_entry"] is False
    assert card["details"]["feature_defaults_are_neutral"] is True
    assert card["details"]["missing_features"] == ["funding_rate"]
    assert endpoint_report["audit_only"] is True
    assert endpoint_report["live_signal_mutation"] is False
    assert endpoint_report["can_missing_features_drive_live_entry"] is False
    assert endpoint_report["feature_defaults_are_neutral"] is True
    assert (
        endpoint_report["feature_contribution_policy"]["missing_feature_policy"]
        == "neutral_blocked"
    )


@pytest.mark.asyncio
async def test_crypto_feature_coverage_audit_marks_cold_start_as_observing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeCryptoFeatureCoverageService:
        async def report(self, *, hours: int = 24, limit: int = 1000) -> dict[str, Any]:
            return {
                "audit_only": True,
                "live_signal_mutation": False,
                "can_missing_features_drive_live_entry": False,
                "feature_defaults_are_neutral": True,
                "status": "warning",
                "decision_sample_count": 0,
                "feature_snapshot_count": 0,
                "waiting_for_decision_samples": True,
                "features": [
                    {"key": "kline_1m", "status": "available"},
                    {"key": "ticker", "status": "available"},
                    {"key": "funding_rate", "status": "missing"},
                ],
                "missing_features": ["funding_rate"],
                "stale_features": [],
                "neutralized_features": ["funding_rate"],
                "symbols_observed": [],
                "feature_contribution_policy": {"missing_feature_policy": "neutral_blocked"},
            }

    monkeypatch.setattr(
        system_audit,
        "CryptoFeatureCoverageService",
        lambda: FakeCryptoFeatureCoverageService(),
    )

    card = await system_audit._crypto_feature_coverage_audit()
    state, label = system_audit._issue_ledger_state(card, cards_by_key={})

    assert card["status"] == "warning"
    assert card["details"]["waiting_for_decision_samples"] is True
    assert card["details"]["feature_snapshot_count"] == 0
    assert state == "observing"
    assert "观察" in label


def test_market_data_warmup_warning_is_observing() -> None:
    card = system_audit._audit_card(
        "market_data",
        "行情与 K线",
        "warning",
        "行情预热扩容中",
        details={
            "warmup_observing": True,
            "missing_timeframes": [],
            "stale_timeframes": ["1m"],
            "covered_timeframes": ["5m", "15m", "1h"],
        },
    )

    state, label = system_audit._issue_ledger_state(card, cards_by_key={})

    assert state == "observing"
    assert "行情数据预热" in label


def test_market_data_zero_coverage_warning_remains_unresolved() -> None:
    card = system_audit._audit_card(
        "market_data",
        "行情与 K线",
        "warning",
        "行情缺失",
        details={
            "warmup_observing": False,
            "missing_timeframes": ["1m", "5m", "15m", "1h"],
            "covered_timeframes": [],
        },
    )

    state, _label = system_audit._issue_ledger_state(card, cards_by_key={})

    assert state == "unresolved"


def test_market_data_stale_websocket_warning_remains_unresolved() -> None:
    card = system_audit._audit_card(
        "market_data",
        "行情与 K线",
        "warning",
        "OKX 实时 ticker 流已失活",
        details={
            "warmup_observing": False,
            "websocket_status_available": True,
            "websocket_connected": True,
            "websocket_stale": True,
            "websocket_ticker_age_seconds": 3600.0,
            "missing_timeframes": [],
            "stale_timeframes": [],
            "covered_timeframes": ["1m", "5m", "15m", "1h"],
        },
    )

    state, _label = system_audit._issue_ledger_state(card, cards_by_key={})

    assert state == "unresolved"


def test_runtime_market_websocket_status_detects_false_online_stream() -> None:
    status = system_audit._runtime_market_websocket_status(
        {
            "available": True,
            "ws_stats": {
                "connected": True,
                "last_ticker_seconds_ago": 3600.0,
                "ticker_stream_stale": True,
                "reconnect_count": 3,
            },
        }
    )

    assert status == {
        "available": True,
        "connected": True,
        "ticker_age_seconds": 3600.0,
        "stale": True,
        "stale_after_seconds": system_audit.MARKET_WEBSOCKET_STALE_SECONDS,
        "reconnect_count": 3,
    }


def test_system_audit_primary_user_facing_reasons_are_chinese() -> None:
    source = (Path(__file__).resolve().parents[1] / "web_dashboard/api/system_audit.py").read_text(
        encoding="utf-8"
    )

    for english_text in (
        "Phase 3 paper resume preflight has been consumed",
        "Strong opportunity classifier is shadow-only",
        "Dynamic fee-after return architecture is ready",
        "High-risk review audit found no required hard-review entries",
        "Missed opportunities remain read-only fee-after return observations",
    ):
        assert english_text not in source

    nodes = system_audit._build_audit_nodes([])
    visible_text = " ".join(
        str(value)
        for node in nodes
        for value in (
            node.get("title"),
            node.get("layer"),
            node.get("impact"),
            *(node.get("checks") or []),
        )
    )

    assert "High-risk review" not in visible_text
    assert "Strong opportunity" not in visible_text
    assert "Shadow missed opportunity" not in visible_text


@pytest.mark.asyncio
async def test_production_source_health_card_exposes_continuous_alert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProductionSourceHealthService:
        async def report(self, **_kwargs: object) -> dict[str, object]:
            return {
                "status": "critical",
                "reason": "continuous_no_production_return_source",
                "continuous_no_source_seconds": 7200.0,
                "production_source_decision_count": 0,
                "normal_paper_executed_count": 1,
                "continuous_no_normal_paper_candidate_seconds": 120.0,
                "paper_trade_alert_active": False,
                "recovery_state": "normal_paper_trading",
            }

    monkeypatch.setattr(
        system_audit,
        "ProductionSourceHealthService",
        FakeProductionSourceHealthService,
    )

    card = await system_audit._production_source_health_audit()

    assert card["key"] == "production_source_health"
    assert card["status"] == "critical"
    assert "近期有已执行决策" in card["summary"]
    assert "正在运行" not in card["summary"]
    assert "实盘开仓权限仍独立受生产门禁控制" in card["summary"]
    assert card["details"]["continuous_no_source_seconds"] == 7200.0
    assert card["details"]["normal_paper_executed_count"] == 1


@pytest.mark.asyncio
async def test_production_source_health_card_exposes_normal_paper_trade_alert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProductionSourceHealthService:
        async def report(self, **_kwargs: object) -> dict[str, object]:
            return {
                "status": "critical",
                "reason": "continuous_no_normal_paper_candidate",
                "continuous_no_source_seconds": 3600.0,
                "production_source_decision_count": 0,
                "normal_paper_executed_count": 2,
                "continuous_no_normal_paper_candidate_seconds": 3600.0,
                "paper_trade_alert_active": True,
                "recovery_state": "normal_paper_candidate_waiting",
            }

    monkeypatch.setattr(
        system_audit,
        "ProductionSourceHealthService",
        FakeProductionSourceHealthService,
    )

    card = await system_audit._production_source_health_audit()

    assert card["key"] == "production_source_health"
    assert card["status"] == "critical"
    assert "模拟盘持续没有生成正常策略候选" in card["summary"]
    assert card["details"]["paper_trade_alert_active"] is True


@pytest.mark.asyncio
async def test_production_source_health_card_explains_quality_gate_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProductionSourceHealthService:
        async def report(self, **_kwargs: object) -> dict[str, object]:
            return {
                "status": "warning",
                "reason": "normal_paper_quality_gate_waiting",
                "continuous_no_source_seconds": 7200.0,
                "production_source_decision_count": 0,
                "normal_paper_executed_count": 0,
                "continuous_no_normal_paper_candidate_seconds": 7200.0,
                "paper_trade_alert_active": True,
                "quality_gated_decision_count": 38,
                "decision_pipeline_active": True,
                "observing": True,
                "hard_failure": False,
                "recovery_state": "normal_paper_quality_gate_waiting",
            }

    monkeypatch.setattr(
        system_audit,
        "ProductionSourceHealthService",
        FakeProductionSourceHealthService,
    )

    card = await system_audit._production_source_health_audit()

    assert card["title"] == "模拟策略质量门禁观察"
    assert "策略评估链路正常" in card["summary"]
    assert "未提交弱候选订单" in card["summary"]
    assert {item["label"]: item["value"] for item in card["evidence"]}["正收益/风险门槛拦截"] == 38


def test_production_source_normal_paper_wait_is_observing_but_failure_is_unresolved() -> None:
    card = {
        "key": "production_source_health",
        "status": "warning",
        "summary": "Waiting for another qualified normal-paper candidate.",
        "details": {
            "reason": "normal_paper_quality_gate_waiting",
            "recovery_state": "normal_paper_quality_gate_waiting",
            "paper_trade_alert_active": True,
            "quality_gated_decision_count": 38,
            "decision_pipeline_active": True,
            "observing": True,
            "hard_failure": False,
        },
    }

    ledger = system_audit._issue_ledger_from_cards([card])
    assert ledger["summary"]["observing"] == 1
    assert ledger["summary"]["unresolved"] == 0
    assert "弱候选被正收益门槛拦截" in ledger["observing"][0]["state_label"]

    card["details"]["hard_failure"] = True
    failed_ledger = system_audit._issue_ledger_from_cards([card])
    assert failed_ledger["summary"]["observing"] == 0
    assert failed_ledger["summary"]["unresolved"] == 1


@pytest.mark.asyncio
async def test_model_training_optional_sources_are_observing_not_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        return {
            "training": {
                "local_ai_tools": {
                    "available": True,
                    "status": "learning_only",
                    "shadow_sample_count": 19979,
                    "trade_sample_count": 1588,
                    "text_sentiment_sample_count": 8000,
                },
                "governance": {"status": "ok"},
            },
            "sources": [
                {
                    "key": "cryptopanic",
                    "name": "CryptoPanic",
                    "group": "api",
                    "enabled": False,
                    "status": "not_configured",
                },
                {
                    "key": "coinmarketcal",
                    "name": "CoinMarketCal",
                    "group": "api",
                    "enabled": False,
                    "status": "not_configured",
                },
                {
                    "key": "newsapi",
                    "name": "NewsAPI",
                    "group": "api",
                    "enabled": False,
                    "status": "not_configured",
                },
            ],
        }

    async def fake_runtime_status() -> dict[str, Any]:
        return {
            "ai_models": [
                {"model": "qwen3.8-27b", "available": True},
            ],
            "local_ai_tools": {"available": True, "api_base": "http://127.0.0.1:18001"},
        }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", fake_runtime_status)
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(monkeypatch)

    card = await system_audit._model_training_audit()
    ledger = system_audit._issue_ledger_from_cards([card])

    assert card["status"] == "warning"
    assert card["summary"] == "模型服务可用；可选增强数据源未配置、模型仍在学习观察。"
    assert card["details"]["hard_failure"] is False
    assert card["details"]["optional_source_warning_count"] == 3
    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert ledger["observing"][0]["key"] == "model_training"


@pytest.mark.asyncio
async def test_model_training_ready_tools_optional_sources_summary_is_specific(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        return {
            "training": {
                "local_ai_tools": {
                    "available": True,
                    "status": "ready",
                    "shadow_sample_count": 19991,
                    "trade_sample_count": 1604,
                    "text_sentiment_sample_count": 8000,
                },
                "governance": {"status": "ok"},
            },
            "sources": [
                {
                    "key": "cryptopanic",
                    "name": "CryptoPanic",
                    "group": "api",
                    "enabled": False,
                    "status": "not_configured",
                }
            ],
        }

    async def fake_runtime_status() -> dict[str, Any]:
        return {
            "ai_models": [
                {"model": "qwen3.8-27b", "available": True},
            ],
            "local_ai_tools": {"available": True, "api_base": "http://127.0.0.1:18001"},
        }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", fake_runtime_status)
    _patch_specialist_shadow_report_path(
        monkeypatch,
        tmp_path,
        {
            "checked_at": datetime.now(UTC).isoformat(),
            "eligible_shadow_count": 1,
            "summary": {"promotion_ready_count": 0, "blocked_count": 1},
            "models": [],
        },
    )
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(monkeypatch)

    card = await system_audit._model_training_audit()

    assert card["status"] == "ok"
    assert card["summary"] == "模型和训练数据状态正常。"
    assert card["details"]["local_ai_tools"]["status"] == "ready"
    assert card["details"]["hard_failure"] is False


@pytest.mark.asyncio
async def test_model_training_unconfigured_local_tools_are_observing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        return {
            "training": {
                "local_ai_tools": {
                    "available": False,
                    "status": "disabled",
                    "shadow_sample_count": 0,
                    "trade_sample_count": 0,
                    "text_sentiment_sample_count": 0,
                },
                "governance": {"status": "error"},
            },
            "sources": [],
        }

    async def fake_runtime_status() -> dict[str, Any]:
        return {
            "ai_models": [],
            "local_ai_tools": {"available": False, "configured": False},
        }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", fake_runtime_status)
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(monkeypatch)

    card = await system_audit._model_training_audit()
    ledger = system_audit._issue_ledger_from_cards([card])

    assert card["status"] == "warning"
    assert card["details"]["hard_failure"] is False
    assert card["details"]["observing"] is True
    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}


@pytest.mark.asyncio
async def test_model_training_auth_failure_remains_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_calls = 0

    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        return {
            "training": {
                "local_ai_tools": {
                    "available": False,
                    "status": "error",
                    "shadow_sample_count": 0,
                    "trade_sample_count": 0,
                    "text_sentiment_sample_count": 0,
                },
                "governance": {"status": "ok"},
            },
            "sources": [],
        }

    async def fake_runtime_status() -> dict[str, Any]:
        nonlocal runtime_calls
        runtime_calls += 1
        return {
            "ai_models": [{"model": "qwen3.8-27b", "available": True}],
            "local_ai_tools": {
                "available": False,
                "api_base": "http://127.0.0.1:18001",
                "health": {"status_category": "auth_failed"},
            },
        }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", fake_runtime_status)
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(monkeypatch)

    card = await system_audit._model_training_audit()
    ledger = system_audit._issue_ledger_from_cards([card])

    assert runtime_calls == 2
    assert card["status"] == "critical"
    assert card["details"]["hard_failure"] is True
    assert ledger["summary"] == {"fixed": 0, "unresolved": 1, "observing": 0, "total": 1}
    assert ledger["unresolved"][0]["key"] == "model_training"


@pytest.mark.asyncio
async def test_model_training_runtime_probe_timeout_is_observing_when_training_is_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        return {
            "training": {
                "local_ai_tools": {
                    "available": True,
                    "status": "learning_only",
                    "shadow_sample_count": 19979,
                    "trade_sample_count": 1588,
                    "text_sentiment_sample_count": 8000,
                },
                "governance": {"status": "ok"},
            },
            "sources": [],
        }

    async def timeout_runtime_status() -> dict[str, Any]:
        raise TimeoutError()

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", timeout_runtime_status)
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(monkeypatch)

    card = await system_audit._model_training_audit()
    ledger = system_audit._issue_ledger_from_cards([card])

    assert card["status"] == "warning"
    assert card["details"]["runtime_probe"]["timeout"] is True
    assert card["details"]["hard_failure"] is False
    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert ledger["observing"][0]["key"] == "model_training"


@pytest.mark.asyncio
async def test_model_training_status_timeout_is_observing_when_runtime_tools_are_healthy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        return {
            "training": {
                "local_ai_tools": {
                    "available": False,
                    "status": "timeout",
                    "training_policy": "current_training_epoch_only",
                    "pre_epoch_data_training_allowed": False,
                    "training_shadow_sample_count": 541,
                    "training_trade_sample_count": 57,
                    "text_sentiment_sample_count": 0,
                },
                "governance": {
                    "status": "ok",
                    "local_ai_tools": {
                        "training_policy": "current_training_epoch_only",
                        "pre_epoch_data_training_allowed": False,
                        "training_shadow_sample_count": 541,
                        "training_trade_sample_count": 57,
                    },
                },
            },
            "sources": [],
        }

    async def fake_runtime_status() -> dict[str, Any]:
        return {
            "ai_models": [{"model": "qwen3-32b-trade", "available": True}],
            "local_ai_tools": {
                "available": True,
                "configured": True,
                "api_base": "http://127.0.0.1:18001",
                "child_endpoints": {
                    "profit_prediction": {"available": True},
                    "time_series_prediction": {"available": True},
                    "sentiment_analysis": {"available": True},
                    "exit_advice": {"available": True},
                },
            },
        }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", fake_runtime_status)
    _patch_historical_trade_fact_audit(
        monkeypatch,
        report={
            "status": "dirty",
            "read_only": True,
            "audit_only": True,
            "cleanup_mode": "quarantine_not_delete",
            "training_policy": "current_training_epoch_only",
            "checked_closed_positions": 57,
            "trainable_closed_positions": 57,
            "quarantined_closed_positions": 0,
            "can_delete_history": False,
            "can_apply_repair": False,
        },
    )
    _patch_artifact_retirement_audit(monkeypatch)
    _patch_specialist_shadow_report_path(
        monkeypatch,
        tmp_path,
        {
            "available": True,
            "completed_count": 0,
            "eligible_shadow_count": 0,
            "model_count": 0,
            "summary": {"promotion_ready_count": 0, "blocked_count": 0},
            "models": [],
        },
    )

    card = await system_audit._model_training_audit()
    ledger = system_audit._issue_ledger_from_cards([card])

    assert card["status"] == "warning"
    assert card["details"]["hard_failure"] is False
    assert card["details"]["observing"] is True
    assert card["details"]["runtime_probe"]["local_ai_tools_available"] is True
    assert card["details"]["phase3_rebuild_readiness"]["sample_floor"]["shadow_sample_count"] == 541
    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}


@pytest.mark.asyncio
async def test_model_training_status_section_error_is_observing_when_runtime_tools_are_healthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        return {
            "training": {
                "local_ai_tools": {
                    "available": False,
                    "status": "error",
                    "section": "local_ai_training_status",
                    "error": "TimeoutError",
                },
                "governance": {"status": "error"},
            },
            "sources": [],
        }

    async def fake_runtime_status() -> dict[str, Any]:
        return {
            "ai_models": [{"model": "qwen3.8-27b", "available": True}],
            "local_ai_tools": {
                "available": True,
                "configured": True,
                "api_base": "http://127.0.0.1:18001",
            },
        }

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", fake_runtime_status)
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(monkeypatch)

    card = await system_audit._model_training_audit()
    ledger = system_audit._issue_ledger_from_cards([card])

    assert card["status"] == "warning"
    assert card["details"]["hard_failure"] is False
    assert card["details"]["local_tools_status_probe_slow"] is True
    assert card["details"]["local_ai_tools"]["section"] == "local_ai_training_status"
    assert card["details"]["local_ai_tools"]["error"] == "TimeoutError"
    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}


@pytest.mark.asyncio
async def test_model_training_dual_probe_timeouts_are_observing_not_hard_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_data_collection_status(
        include_feature_coverage: bool = True,
    ) -> dict[str, Any]:
        return {
            "training": {
                "local_ai_tools": {
                    "available": False,
                    "status": "error",
                    "section": "local_ai_training_status",
                    "error": "TimeoutError",
                },
                "governance": {"status": "error"},
            },
            "sources": [],
        }

    async def timeout_runtime_status() -> dict[str, Any]:
        raise TimeoutError()

    monkeypatch.setattr(
        system_audit.data_collection_api,
        "get_data_collection_status",
        fake_data_collection_status,
    )
    monkeypatch.setattr(system_audit, "collect_platform_runtime_status", timeout_runtime_status)
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(monkeypatch)

    card = await system_audit._model_training_audit()
    ledger = system_audit._issue_ledger_from_cards([card])

    assert card["status"] == "warning"
    assert card["details"]["hard_failure"] is False
    assert card["details"]["observing"] is True
    assert card["details"]["local_tools_probe_timeout"] is True
    assert card["details"]["runtime_probe"]["timeout"] is True
    assert card["details"]["runtime_probe_timeout_is_observing"] is True
    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}


@pytest.mark.asyncio
async def test_okx_reconciliation_audit_reuses_short_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def fake_okx_reconciliation_light_scan(
        days: int,
        max_close_orders: int | None = None,
    ) -> Any:
        nonlocal calls
        calls += 1
        assert days == 14
        assert max_close_orders == system_audit.OKX_RECONCILIATION_AUDIT_MAX_CLOSE_ORDERS
        return SimpleNamespace(
            plans=[
                SimpleNamespace(
                    symbol="PROS/USDT",
                    side="long",
                    quantity=1.0,
                    realized_pnl=-0.82,
                    close_order_id="close-1",
                    closed_at=datetime(2026, 6, 22, tzinfo=UTC),
                )
            ],
            lookback_days=14,
            candidate_order_count=1,
            scanned_order_count=1,
            truncated=False,
            max_close_orders=None,
            duration_seconds=0.012,
            scan_mode="light_close_order_link_summary",
        )

    monkeypatch.setattr(system_audit, "_okx_reconciliation_cache", None)
    monkeypatch.setattr(
        system_audit,
        "_okx_reconciliation_light_scan",
        fake_okx_reconciliation_light_scan,
    )

    first = await system_audit._okx_reconciliation_audit()
    second = await system_audit._okx_reconciliation_audit()

    assert calls == 1
    assert first["details"]["cache"]["hit"] is False
    assert first["details"]["candidate_close_order_count"] == 1
    assert first["details"]["classification_counts"] == {}
    assert first["details"]["repairable_count"] == 1
    assert first["details"]["manual_review_count"] == 0
    assert first["details"]["skipped_candidate_count"] == 0
    assert first["details"]["unscanned_candidate_count"] == 0
    assert first["details"]["root_cause_summary"]["status"] == "dirty"
    assert first["details"]["root_cause_summary"]["repairable_count"] == 1
    assert first["details"]["root_cause_summary"]["training_policy"] == (
        "exclude_dirty_or_unclassified_trade_facts"
    )
    assert first["details"]["training_data_policy"] == {
        "raw_records_preserved": True,
        "cleanup_mode": "quarantine_not_delete",
        "policy": "exclude_dirty_or_unclassified_trade_facts",
        "requires_training_rebuild": True,
    }
    assert first["details"]["sample_plans"][0]["classification"] == {}
    assert second["details"]["cache"]["hit"] is True
    assert second["details"]["missing_closed_positions"] == 1


@pytest.mark.asyncio
async def test_okx_reconciliation_timeout_is_observing_not_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def slow_okx_reconciliation_light_scan(
        days: int,
        max_close_orders: int | None = None,
    ) -> Any:
        assert max_close_orders == system_audit.OKX_RECONCILIATION_AUDIT_MAX_CLOSE_ORDERS
        raise TimeoutError()

    monkeypatch.setattr(system_audit, "_okx_reconciliation_cache", None)
    monkeypatch.setattr(
        system_audit,
        "_okx_reconciliation_light_scan",
        slow_okx_reconciliation_light_scan,
    )

    card = await system_audit._okx_reconciliation_audit()
    ledger = system_audit._issue_ledger_from_cards([card])

    assert card["status"] == "ok"
    assert card["details"]["timeout"] is True
    assert ledger["summary"] == {"fixed": 1, "unresolved": 0, "observing": 0, "total": 1}


@pytest.mark.asyncio
async def test_okx_reconciliation_light_scan_plans_only_deterministic_unlinked_orders(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    from db.session import close_db, get_session_ctx, init_db
    from models.decision import AIDecision
    from models.trade import Order, Position

    await close_db()
    db_path = tmp_path / "audit.db"
    now = datetime(2026, 6, 22, 4, 0, tzinfo=UTC)
    monkeypatch.setattr(
        system_audit.settings,
        "database_url",
        f"sqlite+aiosqlite:///{db_path.as_posix()}",
    )
    monkeypatch.setattr(system_audit, "_now", lambda: now)
    monkeypatch.setattr(
        system_audit,
        "load_training_epoch_start",
        lambda: now - timedelta(minutes=30),
    )
    monkeypatch.setattr(system_audit, "_okx_reconciliation_cache", None)

    await init_db()
    try:
        async with get_session_ctx() as session:
            entry_decision = AIDecision(
                model_name="test_model",
                symbol="PROS/USDT",
                action="long",
                confidence=0.8,
                raw_llm_response={},
                was_executed=True,
                created_at=(now - timedelta(minutes=15)).replace(tzinfo=None),
            )
            decision = AIDecision(
                model_name="test_model",
                symbol="PROS/USDT",
                action="close_long",
                confidence=0.8,
                raw_llm_response={},
                was_executed=True,
                created_at=(now - timedelta(minutes=5)).replace(tzinfo=None),
            )
            linked_decision = AIDecision(
                model_name="test_model",
                symbol="BTC/USDT",
                action="close_short",
                confidence=0.8,
                raw_llm_response={},
                was_executed=True,
                created_at=(now - timedelta(minutes=4)).replace(tzinfo=None),
            )
            pre_epoch_decision = AIDecision(
                model_name="test_model",
                symbol="FIL/USDT",
                action="close_long",
                confidence=0.8,
                raw_llm_response={},
                was_executed=True,
                created_at=(now - timedelta(hours=1)).replace(tzinfo=None),
            )
            skipped_decision = AIDecision(
                model_name="test_model",
                symbol="ENA/USDT",
                action="close_long",
                confidence=0.8,
                raw_llm_response={},
                was_executed=True,
                created_at=(now - timedelta(minutes=3)).replace(tzinfo=None),
            )
            session.add_all(
                [
                    entry_decision,
                    decision,
                    linked_decision,
                    pre_epoch_decision,
                    skipped_decision,
                ]
            )
            await session.flush()
            session.add_all(
                [
                    Order(
                        model_name="test_model",
                        execution_mode="paper",
                        decision_id=entry_decision.id,
                        symbol="PROS/USDT",
                        side="buy",
                        order_type="market",
                        quantity=9,
                        price=0.4,
                        status="filled",
                        exchange_order_id="entry-pros",
                        filled_at=(now - timedelta(minutes=15)).replace(tzinfo=None),
                        created_at=(now - timedelta(minutes=15)).replace(tzinfo=None),
                    ),
                    Order(
                        model_name="test_model",
                        execution_mode="paper",
                        decision_id=decision.id,
                        symbol="PROS/USDT",
                        side="sell",
                        order_type="market",
                        quantity=9,
                        price=0.3,
                        status="filled",
                        exchange_order_id="close-missing",
                        filled_at=(now - timedelta(minutes=5)).replace(tzinfo=None),
                        created_at=(now - timedelta(minutes=5)).replace(tzinfo=None),
                    ),
                    Order(
                        model_name="test_model",
                        execution_mode="paper",
                        decision_id=linked_decision.id,
                        symbol="BTC/USDT",
                        side="buy",
                        order_type="market",
                        quantity=1,
                        price=60000,
                        status="filled",
                        exchange_order_id="close-linked",
                        filled_at=(now - timedelta(minutes=4)).replace(tzinfo=None),
                        created_at=(now - timedelta(minutes=4)).replace(tzinfo=None),
                    ),
                    Order(
                        model_name="test_model",
                        execution_mode="paper",
                        decision_id=pre_epoch_decision.id,
                        symbol="FIL/USDT",
                        side="sell",
                        order_type="market",
                        quantity=10,
                        price=1.5,
                        status="filled",
                        exchange_order_id="pre-epoch-close-missing",
                        filled_at=(now - timedelta(hours=1)).replace(tzinfo=None),
                        created_at=(now - timedelta(hours=1)).replace(tzinfo=None),
                    ),
                    Order(
                        model_name="test_model",
                        execution_mode="paper",
                        decision_id=skipped_decision.id,
                        symbol="ENA/USDT",
                        side="sell",
                        order_type="market",
                        quantity=2,
                        price=0.5,
                        status="filled",
                        exchange_order_id="close-without-deterministic-plan",
                        filled_at=(now - timedelta(minutes=3)).replace(tzinfo=None),
                        created_at=(now - timedelta(minutes=3)).replace(tzinfo=None),
                    ),
                    Position(
                        model_name="test_model",
                        execution_mode="paper",
                        symbol="BTC/USDT",
                        side="short",
                        quantity=1,
                        entry_price=61000,
                        current_price=60000,
                        is_open=False,
                        realized_pnl=1000,
                        close_exchange_order_id="close-linked",
                        closed_at=(now - timedelta(minutes=4)).replace(tzinfo=None),
                        created_at=(now - timedelta(minutes=20)).replace(tzinfo=None),
                    ),
                ]
            )

        card = await system_audit._okx_reconciliation_audit()

        assert card["status"] == "warning"
        assert card["details"]["scan_mode"] == "light_close_order_link_summary"
        assert card["details"]["candidate_close_order_count"] == 3
        assert card["details"]["scanned_close_order_count"] == 3
        assert card["details"]["missing_closed_positions"] == 1
        assert card["details"]["manual_review_count"] == 0
        assert card["details"]["repairable_count"] == 1
        assert card["details"]["skipped_candidate_count"] == 1
        assert card["details"]["classification_counts"]["linked"] == 1
        assert card["details"]["root_cause_summary"]["status"] == "dirty"
        assert card["details"]["root_cause_summary"]["repairable_count"] == 1
        assert card["details"]["root_cause_summary"]["root_causes"][0]["code"] == (
            "deterministic_repair_available"
        )
        assert card["details"]["training_data_policy"]["cleanup_mode"] == ("quarantine_not_delete")
        assert card["details"]["training_data_policy"]["requires_training_rebuild"] is True
        assert card["details"]["sample_plans"][0]["exchange_order_id"] == "close-missing"
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_okx_reconciliation_light_scan_covers_only_conserved_partial_exits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    from db.session import close_db, get_session_ctx, init_db
    from models.decision import AIDecision
    from models.trade import Order, Position

    await close_db()
    db_path = tmp_path / "partial-exit-audit.db"
    now = datetime(2026, 6, 22, 4, 0, tzinfo=UTC)
    monkeypatch.setattr(
        system_audit.settings,
        "database_url",
        f"sqlite+aiosqlite:///{db_path.as_posix()}",
    )
    monkeypatch.setattr(system_audit, "_now", lambda: now)
    monkeypatch.setattr(
        system_audit,
        "load_training_epoch_start",
        lambda: now - timedelta(hours=1),
    )

    await init_db()
    try:
        async with get_session_ctx() as session:
            valid_entry_decision = AIDecision(
                model_name="test_model",
                symbol="CRV/USDT",
                action="long",
                confidence=0.8,
                raw_llm_response={},
                was_executed=True,
                created_at=(now - timedelta(minutes=20)).replace(tzinfo=None),
            )
            valid_close_decision = AIDecision(
                model_name="test_model",
                symbol="CRV/USDT",
                action="close_long",
                confidence=0.8,
                raw_llm_response={},
                was_executed=True,
                created_at=(now - timedelta(minutes=10)).replace(tzinfo=None),
            )
            mismatch_entry_decision = AIDecision(
                model_name="test_model",
                symbol="BAD/USDT",
                action="long",
                confidence=0.8,
                raw_llm_response={},
                was_executed=True,
                created_at=(now - timedelta(minutes=18)).replace(tzinfo=None),
            )
            mismatch_close_decision = AIDecision(
                model_name="test_model",
                symbol="BAD/USDT",
                action="close_long",
                confidence=0.8,
                raw_llm_response={},
                was_executed=True,
                created_at=(now - timedelta(minutes=8)).replace(tzinfo=None),
            )
            session.add_all(
                [
                    valid_entry_decision,
                    valid_close_decision,
                    mismatch_entry_decision,
                    mismatch_close_decision,
                ]
            )
            await session.flush()
            session.add_all(
                [
                    Order(
                        model_name="test_model",
                        execution_mode="paper",
                        decision_id=valid_entry_decision.id,
                        symbol="CRV/USDT",
                        side="buy",
                        order_type="market",
                        quantity=3,
                        price=0.2,
                        status="filled",
                        exchange_order_id="crv-entry",
                        filled_at=(now - timedelta(minutes=20)).replace(tzinfo=None),
                        created_at=(now - timedelta(minutes=20)).replace(tzinfo=None),
                    ),
                    Order(
                        model_name="test_model",
                        execution_mode="paper",
                        decision_id=valid_close_decision.id,
                        symbol="CRV/USDT",
                        side="sell",
                        order_type="market",
                        quantity=2,
                        price=0.21,
                        status="filled",
                        exchange_order_id="crv-partial-close",
                        filled_at=(now - timedelta(minutes=10)).replace(tzinfo=None),
                        created_at=(now - timedelta(minutes=10)).replace(tzinfo=None),
                    ),
                    Position(
                        model_name="test_model",
                        execution_mode="paper",
                        symbol="CRV/USDT",
                        side="long",
                        quantity=1,
                        entry_price=0.2,
                        current_price=0.21,
                        is_open=True,
                        entry_exchange_order_id="crv-entry",
                        created_at=(now - timedelta(minutes=20)).replace(tzinfo=None),
                    ),
                    Order(
                        model_name="test_model",
                        execution_mode="paper",
                        decision_id=mismatch_entry_decision.id,
                        symbol="BAD/USDT",
                        side="buy",
                        order_type="market",
                        quantity=3,
                        price=1.0,
                        status="filled",
                        exchange_order_id="bad-entry",
                        filled_at=(now - timedelta(minutes=18)).replace(tzinfo=None),
                        created_at=(now - timedelta(minutes=18)).replace(tzinfo=None),
                    ),
                    Order(
                        model_name="test_model",
                        execution_mode="paper",
                        decision_id=mismatch_close_decision.id,
                        symbol="BAD/USDT",
                        side="sell",
                        order_type="market",
                        quantity=2,
                        price=1.1,
                        status="filled",
                        exchange_order_id="bad-partial-close",
                        filled_at=(now - timedelta(minutes=8)).replace(tzinfo=None),
                        created_at=(now - timedelta(minutes=8)).replace(tzinfo=None),
                    ),
                    Position(
                        model_name="test_model",
                        execution_mode="paper",
                        symbol="BAD/USDT",
                        side="long",
                        quantity=2,
                        entry_price=1.0,
                        current_price=1.1,
                        is_open=True,
                        entry_exchange_order_id="bad-entry",
                        created_at=(now - timedelta(minutes=18)).replace(tzinfo=None),
                    ),
                ]
            )

        report = await system_audit._okx_reconciliation_light_scan(days=14)

        assert report.candidate_order_count == 2
        assert report.classification_counts == {
            "linked": 0,
            "official_history_covered": 0,
            "partial_exit_covered": 1,
            "repairable": 1,
            "manual_review": 0,
            "skipped_or_not_repairable": 0,
            "unscanned": 0,
        }
        assert report.partial_exit_covered_count == 1
        assert report.repairable_count == 1
        assert report.manual_review_count == 0
        assert [plan.exchange_order_id for plan in report.plans] == ["bad-partial-close"]
        partial_exit = next(
            item
            for item in report.plan_classifications
            if item["close_exchange_order_id"] == "crv-partial-close"
        )
        assert partial_exit["status"] == "covered"
        assert partial_exit["reason"] == "open_position_quantity_conservation"
        assert partial_exit["entry_quantity"] == 3.0
        assert partial_exit["partial_exit_quantity"] == 2.0
        assert partial_exit["remaining_quantity"] == 1.0
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_trade_loop_recent_restart_without_decisions_is_observing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    from db.session import close_db, init_db

    await close_db()
    db_path = tmp_path / "audit.db"
    now = datetime(2026, 6, 22, 4, 30, tzinfo=UTC)
    started_at = now - timedelta(seconds=75)
    monkeypatch.setattr(
        system_audit.settings,
        "database_url",
        f"sqlite+aiosqlite:///{db_path.as_posix()}",
    )
    monkeypatch.setattr(system_audit, "_now", lambda: now)
    monkeypatch.setattr(
        system_audit,
        "_load_trading_runtime_audit_window",
        lambda: {
            "available": True,
            "started_at": started_at,
            "started_at_iso": started_at.isoformat(),
            "heartbeat_at": now - timedelta(seconds=5),
            "heartbeat_at_iso": (now - timedelta(seconds=5)).isoformat(),
            "running": True,
            "mode": "paper",
            "decision_interval": 30,
        },
    )

    await init_db()
    try:
        card = await system_audit._trade_loop_audit()
        ledger = system_audit._issue_ledger_from_cards([card])

        assert card["status"] == "warning"
        assert card["details"]["cold_start"] is True
        assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
        assert ledger["observing"][0]["key"] == "trade_loop"
    finally:
        await close_db()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expected_status", "controlled"),
    [("paper", "critical", False), ("live", "warning", True)],
)
async def test_trade_loop_production_no_go_does_not_hide_stalled_paper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    mode: str,
    expected_status: str,
    controlled: bool,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings, "database_url", f"sqlite+aiosqlite:///{(tmp_path / 'audit.db').as_posix()}"
    )
    now = datetime.now(UTC)
    monkeypatch.setattr(system_audit, "_now", lambda: now)
    monkeypatch.setattr(
        system_audit.mode_manager, "get_state", lambda: {"mode": mode, "paused": False}
    )
    monkeypatch.setattr(
        system_audit,
        "_load_trading_runtime_audit_window",
        lambda: {
            "mode": mode,
            "running": True,
            "started_at": now - timedelta(hours=1),
            "heartbeat_at": now - timedelta(minutes=20),
            "decision_interval": 30,
        },
    )
    monkeypatch.setattr(
        system_audit,
        "_phase3_dynamic_return_gate_status",
        lambda: {"ready": False, "controlled_no_go": True},
    )
    await init_db()
    try:
        card = await system_audit._trade_loop_audit()
        assert card["status"] == expected_status
        assert card["details"]["controlled_no_go"] is controlled
        assert card["details"]["stale_runtime_heartbeat"] is True
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_trade_loop_paused_market_analysis_is_observing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    from db.session import close_db, init_db

    await close_db()
    db_path = tmp_path / "audit.db"
    now = datetime(2026, 6, 22, 5, 30, tzinfo=UTC)
    started_at = now - timedelta(minutes=45)
    heartbeat_at = now - timedelta(seconds=4)
    monkeypatch.setattr(
        system_audit.settings,
        "database_url",
        f"sqlite+aiosqlite:///{db_path.as_posix()}",
    )
    monkeypatch.setattr(system_audit, "_now", lambda: now)
    monkeypatch.setattr(
        system_audit.mode_manager,
        "get_state",
        lambda: {
            "mode": "paper",
            "paused": True,
            "mode_changed_at": (now - timedelta(minutes=2)).isoformat(),
        },
    )
    monkeypatch.setattr(
        system_audit,
        "_load_trading_runtime_audit_window",
        lambda: {
            "available": True,
            "started_at": started_at,
            "started_at_iso": started_at.isoformat(),
            "heartbeat_at": heartbeat_at,
            "heartbeat_at_iso": heartbeat_at.isoformat(),
            "running": True,
            "paused": False,
            "mode": "paper",
            "decision_interval": 30,
            "current_stage": "idle",
            "market_current_stage": "idle",
            "market_round_active": False,
            "last_market_round_started_at": None,
        },
    )

    await init_db()
    try:
        card = await system_audit._trade_loop_audit()
        ledger = system_audit._issue_ledger_from_cards([card])

        assert card["status"] == "warning"
        assert card["details"]["market_analysis_paused"] is True
        assert card["details"]["runtime_window"]["paused"] is True
        assert card["details"]["runtime_window"]["reported_paused"] is False
        assert (
            card["details"]["runtime_window"]["pause_source"]
            == "trading_mode_manager_persisted_control"
        )
        assert "paused" in card["summary"].lower()
        assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
        assert ledger["observing"][0]["key"] == "trade_loop"
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_trade_loop_orderless_but_healthy_runtime_is_observing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    from db.session import close_db, init_db
    from models.decision import AIDecision

    await close_db()
    db_path = tmp_path / "audit.db"
    now = datetime(2026, 6, 22, 6, 30, tzinfo=UTC)
    started_at = now - timedelta(minutes=45)
    heartbeat_at = now - timedelta(seconds=4)
    monkeypatch.setattr(
        system_audit.settings,
        "database_url",
        f"sqlite+aiosqlite:///{db_path.as_posix()}",
    )
    monkeypatch.setattr(system_audit, "_now", lambda: now)
    monkeypatch.setattr(
        system_audit,
        "_load_trading_runtime_audit_window",
        lambda: {
            "available": True,
            "started_at": started_at,
            "started_at_iso": started_at.isoformat(),
            "heartbeat_at": heartbeat_at,
            "heartbeat_at_iso": heartbeat_at.isoformat(),
            "running": True,
            "paused": False,
            "mode": "paper",
            "decision_interval": 30,
            "current_stage": "idle",
            "market_current_stage": "idle",
            "market_round_active": False,
        },
    )

    await init_db()
    try:
        from db.session import get_session_ctx

        async with get_session_ctx() as session:
            session.add_all(
                AIDecision(
                    model_name="test",
                    symbol=f"TEST{i}/USDT",
                    action="hold",
                    confidence=0.1,
                    raw_llm_response={},
                    created_at=(now - timedelta(minutes=i % 90)).replace(tzinfo=None),
                )
                for i in range(40)
            )
            await session.commit()

        card = await system_audit._trade_loop_audit()
        ledger = system_audit._issue_ledger_from_cards([card])

        assert card["status"] == "warning"
        assert card["details"]["orderless_observation"] is True
        assert card["details"]["runtime_heartbeat_fresh"] is True
        assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
        assert ledger["observing"][0]["state_label"] == "观察项 / 有分析但当前未触发订单"
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_runtime_text_integrity_audit_reports_recent_suspects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_collect_runtime_text_integrity_report(
        *, hours: int, limit_per_table: int, example_limit: int
    ) -> dict[str, Any]:
        assert hours == system_audit.AUDIT_WINDOWS["strategy_hours"]
        assert limit_per_table > 0
        assert example_limit > 0
        return {
            "status": "warning",
            "scanned_records": 5,
            "suspected_records": 2,
            "suspected_fields": 3,
            "repairable_count": 1,
            "by_table": {"ai_decisions": {"suspected_records": 2}},
            "examples": [{"table": "ai_decisions", "field": "execution_reason"}],
            "policy": {"dry_run": True, "mutates_database": False},
        }

    monkeypatch.setattr(
        system_audit,
        "collect_runtime_text_integrity_report",
        fake_collect_runtime_text_integrity_report,
    )

    card = await system_audit._runtime_text_integrity_audit()

    assert card["key"] == "runtime_text_integrity"
    assert card["status"] == "warning"
    assert card["details"]["suspected_records"] == 2
    assert card["details"]["policy"]["dry_run"] is True
    assert {item["label"]: item["value"] for item in card["evidence"]} == {
        "扫描记录": 5,
        "疑似记录": 2,
        "疑似字段": 3,
        "可自动修复字段": 1,
    }
    assert "写入边界" in " ".join(card["next_actions"])


def test_strategy_gate_contract_audit_tracks_parameterized_strategy_constants() -> None:
    card = system_audit._strategy_gate_contract_audit()

    assert card["status"] == "ok"
    assert card["details"]["trading_parameter_version"] == DEFAULT_TRADING_PARAMS.version
    assert card["details"]["hidden_strategy_constant_count"] == 0
    assert card["details"]["ensemble_top_level_constant_count"] > 0
    assert "ACTION_SCORE" in card["details"]["allowed_top_level_constants"]
    assert any(item["label"] == "策略参数版本" for item in card["evidence"])


def test_issue_ledger_observes_strategy_closed_loop_history_and_sample_warnings() -> None:
    strategy_closed_loop = system_audit._audit_card(
        "strategy_closed_loop",
        "Strategy closed loop",
        "warning",
        "Historical or sample-limited warning only.",
        details={
            "current_runtime_window": {
                "historical_legacy_issues": False,
                "weak_executed_count": 0,
                "fast_loss_under_15m_count": 0,
                "entry_decision_count": 2,
                "high_quality_entry_count": 0,
            },
            "diagnostics": {
                "current_weak_executed": False,
                "current_no_high_quality_entries": False,
                "current_fast_loss_cluster": False,
                "current_ml_not_effective": False,
                "shadow_only_executed": False,
                "executed_without_order": False,
                "historical_weak_executed": False,
                "historical_no_high_quality_entries": False,
                "historical_fast_loss_cluster": False,
                "historical_ml_not_effective": True,
                "insufficient_effectiveness_samples": True,
                "historical_legacy_issues": False,
            },
        },
    )

    ledger = system_audit._issue_ledger_from_cards([strategy_closed_loop])

    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert ledger["observing"][0]["key"] == "strategy_closed_loop"


def test_issue_ledger_observes_strategy_closed_loop_current_ml_only_warning() -> None:
    strategy_closed_loop = system_audit._audit_card(
        "strategy_closed_loop",
        "Strategy closed loop",
        "warning",
        "Current runtime ML is still not contributing.",
        details={
            "current_runtime_window": {
                "historical_legacy_issues": False,
                "weak_executed_count": 0,
                "fast_loss_under_15m_count": 0,
                "entry_decision_count": 14,
                "high_quality_entry_count": 7,
                "ml_usable_rate": 0.0,
            },
            "diagnostics": {
                "current_weak_executed": False,
                "current_no_high_quality_entries": False,
                "current_fast_loss_cluster": False,
                "current_ml_not_effective": True,
                "shadow_only_executed": False,
                "executed_without_order": False,
                "historical_ml_not_effective": True,
                "insufficient_effectiveness_samples": True,
            },
        },
    )

    ledger = system_audit._issue_ledger_from_cards([strategy_closed_loop])

    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert ledger["observing"][0]["key"] == "strategy_closed_loop"


def test_issue_ledger_keeps_strategy_closed_loop_current_quality_warning_unresolved() -> None:
    strategy_closed_loop = system_audit._audit_card(
        "strategy_closed_loop",
        "Strategy closed loop",
        "warning",
        "Current runtime still has quality problems.",
        details={
            "current_runtime_window": {
                "historical_legacy_issues": False,
                "weak_executed_count": 0,
                "fast_loss_under_15m_count": 0,
                "entry_decision_count": 24,
                "high_quality_entry_count": 0,
            },
            "diagnostics": {
                "current_weak_executed": False,
                "current_no_high_quality_entries": True,
                "current_fast_loss_cluster": False,
                "current_ml_not_effective": False,
                "shadow_only_executed": False,
                "executed_without_order": False,
                "historical_ml_not_effective": True,
                "insufficient_effectiveness_samples": True,
            },
        },
    )

    ledger = system_audit._issue_ledger_from_cards([strategy_closed_loop])

    assert ledger["summary"] == {"fixed": 0, "unresolved": 1, "observing": 0, "total": 1}
    assert ledger["unresolved"][0]["key"] == "strategy_closed_loop"


def test_issue_ledger_moves_strategy_quality_to_observing_when_closed_loop_is_legacy() -> None:
    strategy_quality = system_audit._audit_card(
        "strategy_quality",
        "策略质量",
        "warning",
        "存在快亏平、弱证据误执行或多数开仓候选净收益为负。",
    )
    strategy_closed_loop = system_audit._audit_card(
        "strategy_closed_loop",
        "策略闭环审计",
        "warning",
        "24小时历史窗口仍有遗留问题；当前运行窗口暂未复现硬执行错误，需继续观察新样本。",
        details={
            "current_runtime_window": {
                "historical_legacy_issues": True,
                "weak_executed_count": 0,
                "fast_loss_under_15m_count": 0,
            },
            "diagnostics": {
                "current_weak_executed": False,
                "current_no_high_quality_entries": False,
                "current_fast_loss_cluster": False,
                "current_ml_not_effective": False,
            },
        },
    )

    ledger = system_audit._issue_ledger_from_cards([strategy_quality, strategy_closed_loop])

    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 2, "total": 2}
    assert {item["key"] for item in ledger["observing"]} == {
        "strategy_quality",
        "strategy_closed_loop",
    }


def test_issue_ledger_marks_shadow_only_governance_warnings_as_observing() -> None:
    cards = [
        system_audit._audit_card(
            "model_expert_health",
            "模型/专家体检",
            "warning",
            "发现组件需要影子观察。",
            details={
                "audit_only": True,
                "live_weight_mutation": False,
                "disable_or_replace_count": 0,
                "reduce_weight_count": 0,
            },
        ),
        system_audit._audit_card(
            "model_expert_competition",
            "模型/专家竞赛",
            "warning",
            "竞赛缺少 baseline 样本。",
            details={
                "audit_only": True,
                "live_weight_mutation": False,
                "can_apply_live_weight": False,
            },
        ),
        system_audit._audit_card(
            "high_risk_review_audit",
            "High-risk review",
            "warning",
            "Hard-review gate is observing blocked entries.",
            details={
                "audit_only": True,
                "read_only": True,
                "live_entry_mutation": False,
                "can_bypass_risk_controls": False,
                "can_force_open": False,
                "summary": {"executed_without_required_review_count": 0},
            },
        ),
        system_audit._audit_card(
            "crypto_feature_coverage",
            "数字货币特征覆盖",
            "warning",
            "缺失特征已中性阻断。",
            details={
                "audit_only": True,
                "live_signal_mutation": False,
                "can_missing_features_drive_live_entry": False,
                "feature_defaults_are_neutral": True,
            },
        ),
        system_audit._audit_card(
            "shadow_missed_opportunity",
            "Shadow missed opportunity",
            "warning",
            "Missed opportunity loop is observing.",
            details={
                "audit_only": True,
                "live_entry_mutation": False,
                "can_bypass_risk_controls": False,
                "weak_evidence_execution_allowed": False,
                "global_missed_count_can_drive_entries": False,
            },
        ),
        system_audit._audit_card(
            "strong_opportunity",
            "Strong opportunity",
            "warning",
            "Strong opportunity classifier is shadow-only.",
            details={
                "audit_only": True,
                "live_entry_mutation": False,
                "live_sizing_mutation": False,
                "can_bypass_risk_controls": False,
                "can_force_open": False,
                "can_apply_live_sizing": False,
            },
        ),
        system_audit._audit_card(
            "position_capacity_release",
            "Position capacity release",
            "warning",
            "Capacity release audit is observing.",
            details={
                "audit_only": True,
                "live_exit_mutation": False,
                "live_entry_mutation": False,
                "live_sizing_mutation": False,
                "can_force_close": False,
                "can_close_winners": False,
                "can_bypass_risk_controls": False,
            },
        ),
        system_audit._audit_card(
            "strategy_signal_root_cause",
            "策略信号根因",
            "warning",
            "Strategy signal root-cause audit is observing.",
            details={
                "audit_only": True,
                "read_only": True,
                "live_entry_mutation": False,
                "live_sizing_mutation": False,
                "live_leverage_mutation": False,
                "can_force_open": False,
                "can_override_thresholds": False,
                "can_change_ml_readiness": False,
                "can_bypass_risk_controls": False,
            },
        ),
    ]

    ledger = system_audit._issue_ledger_from_cards(cards)

    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 8, "total": 8}
    assert {item["key"] for item in ledger["observing"]} == {
        "model_expert_health",
        "model_expert_competition",
        "high_risk_review_audit",
        "crypto_feature_coverage",
        "shadow_missed_opportunity",
        "strong_opportunity",
        "position_capacity_release",
        "strategy_signal_root_cause",
    }


def test_strong_opportunity_warning_is_observing_and_linked_to_strategy_node() -> None:
    card = system_audit._audit_card(
        "strong_opportunity",
        "Strong opportunity",
        "warning",
        "Strong opportunity classifier is shadow-only.",
        details={
            "audit_only": True,
            "live_entry_mutation": False,
            "live_sizing_mutation": False,
            "can_bypass_risk_controls": False,
            "can_force_open": False,
            "can_apply_live_sizing": False,
        },
    )

    ledger = system_audit._issue_ledger_from_cards([card])
    nodes = {node["key"]: node for node in system_audit._build_audit_nodes([card])}

    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert ledger["observing"][0]["key"] == "strong_opportunity"
    assert nodes["strong_opportunity"]["state"] == "observing"
    assert nodes["strong_opportunity"]["display_status"] == "warning"
    assert "strong_opportunity" in nodes["strategy_decision"]["card_keys"]
    assert nodes["strategy_decision"]["state"] == "observing"


def test_high_risk_review_warning_is_observing_and_linked_to_risk_nodes() -> None:
    card = system_audit._audit_card(
        "high_risk_review_audit",
        "High-risk review",
        "warning",
        "Hard-review gate is observing blocked entries.",
        details={
            "audit_only": True,
            "read_only": True,
            "live_entry_mutation": False,
            "can_bypass_risk_controls": False,
            "can_force_open": False,
            "summary": {"executed_without_required_review_count": 0},
        },
    )

    ledger = system_audit._issue_ledger_from_cards([card])
    nodes = {node["key"]: node for node in system_audit._build_audit_nodes([card])}

    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert ledger["observing"][0]["key"] == "high_risk_review_audit"
    assert nodes["high_risk_review_audit"]["state"] == "observing"
    assert nodes["high_risk_review_audit"]["display_status"] == "warning"
    assert "high_risk_review_audit" in nodes["strategy_decision"]["card_keys"]
    assert "high_risk_review_audit" in nodes["risk_guard"]["card_keys"]
    assert nodes["strategy_decision"]["state"] == "observing"
    assert nodes["risk_guard"]["state"] == "observing"


def test_position_capacity_release_warning_is_observing_and_linked_to_strategy_node() -> None:
    card = system_audit._audit_card(
        "position_capacity_release",
        "Position capacity release",
        "warning",
        "Capacity release audit is observing.",
        details={
            "audit_only": True,
            "live_exit_mutation": False,
            "live_entry_mutation": False,
            "live_sizing_mutation": False,
            "can_force_close": False,
            "can_close_winners": False,
            "can_bypass_risk_controls": False,
        },
    )

    ledger = system_audit._issue_ledger_from_cards([card])
    nodes = {node["key"]: node for node in system_audit._build_audit_nodes([card])}

    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert ledger["observing"][0]["key"] == "position_capacity_release"
    assert nodes["position_capacity_release"]["state"] == "observing"
    assert nodes["position_capacity_release"]["display_status"] == "warning"
    assert "position_capacity_release" in nodes["strategy_decision"]["card_keys"]
    assert nodes["strategy_decision"]["state"] == "observing"


def test_strategy_signal_root_cause_warning_is_observing_and_linked_to_strategy_node() -> None:
    card = system_audit._audit_card(
        "strategy_signal_root_cause",
        "策略信号根因",
        "warning",
        "Signal chain blockers are under read-only audit.",
        details={
            "audit_only": True,
            "read_only": True,
            "live_entry_mutation": False,
            "live_sizing_mutation": False,
            "live_leverage_mutation": False,
            "can_force_open": False,
            "can_override_thresholds": False,
            "can_change_ml_readiness": False,
            "can_bypass_risk_controls": False,
        },
    )

    ledger = system_audit._issue_ledger_from_cards([card])
    nodes = {node["key"]: node for node in system_audit._build_audit_nodes([card])}

    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert ledger["observing"][0]["key"] == "strategy_signal_root_cause"
    assert nodes["strategy_signal_root_cause"]["state"] == "observing"
    assert nodes["strategy_signal_root_cause"]["display_status"] == "warning"
    assert "strategy_signal_root_cause" in nodes["strategy_decision"]["card_keys"]
    assert "strategy_signal_root_cause" in nodes["strategy_closed_loop"]["card_keys"]
    assert nodes["strategy_decision"]["state"] == "observing"


def test_strategy_signal_root_cause_safety_wrapper_locks_scheduler_samples() -> None:
    report = system_audit._safe_strategy_signal_root_cause_report(
        {
            "status": "warning",
            "root_causes": [{"code": "dynamic_capacity_constrained"}],
            "scheduler": {
                "latest_samples": [
                    {
                        "symbol": "BTC/USDT",
                        "can_force_open": True,
                        "can_override_thresholds": True,
                        "can_bypass_risk_controls": True,
                    }
                ],
            },
        }
    )

    assert report["read_only"] is True
    assert report["audit_only"] is True
    assert report["live_entry_mutation"] is False
    assert report["can_force_open"] is False
    assert report["can_override_thresholds"] is False
    assert report["can_bypass_risk_controls"] is False
    assert report["root_causes"][0]["can_force_open"] is False
    scheduler = report["scheduler"]
    assert scheduler["read_only"] is True
    assert scheduler["audit_only"] is True
    assert scheduler["live_entry_mutation"] is False
    assert scheduler["live_sizing_mutation"] is False
    assert scheduler["live_leverage_mutation"] is False
    assert scheduler["can_force_open"] is False
    assert scheduler["can_override_thresholds"] is False
    assert scheduler["can_bypass_risk_controls"] is False
    sample = scheduler["latest_samples"][0]
    assert sample["can_force_open"] is False
    assert sample["can_override_thresholds"] is False
    assert sample["can_bypass_risk_controls"] is False


@pytest.mark.asyncio
async def test_okx_trade_fact_integrity_audit_marks_nodes_and_ledger(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    assert system_audit.OKX_TRADE_FACT_INTEGRITY_TIMEOUT_SECONDS >= 15.0
    _patch_okx_daily_report_path(
        monkeypatch,
        tmp_path,
        {
            "status": "warning",
            "generated_at": datetime.now(UTC).isoformat(),
            "requires_attention": False,
            "can_open_new_entries": False,
            "can_refresh_training": True,
            "operational_gates": {
                "entry_blocked": True,
                "training_blocked": False,
                "attention_buckets": {"entry": 1, "training": 0, "manual_review": 0},
                "entry_blockers": [
                    {
                        "code": "trading_runtime_heartbeat_stale",
                        "card_key": "okx_trade_fact_integrity",
                        "status": "runtime_heartbeat_stale",
                        "requires_attention": False,
                    }
                ],
                "training_blockers": [],
                "attention_items": [],
            },
            "issue_ledger": {"summary": {"fixed": 3, "observing": 1, "unresolved": 0, "total": 4}},
        },
    )

    class FakeTradeFactIntegrityService:
        async def audit(self) -> dict[str, Any]:
            return {
                "read_only": True,
                "status": "critical",
                "checked_orders": 4,
                "checked_positions": 2,
                "issue_count": 2,
                "critical_count": 1,
                "warning_count": 1,
                "issues": [
                    {
                        "kind": "symbol_alias_mismatch",
                        "severity": "critical",
                        "order_id": 101,
                        "expected_symbol": "H/USDT",
                        "symbol": "WLFI/USDT",
                    }
                ],
            }

    monkeypatch.setattr(
        system_audit,
        "OkxTradeFactIntegrityService",
        lambda **_kwargs: FakeTradeFactIntegrityService(),
    )

    async def fake_collect_position_fact_link_scan_report(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            lookback_days=14,
            candidate_link_count=0,
            repairable_count=0,
            manual_review_count=0,
            classification_counts={"repairable": 0, "manual_review": 0},
            scanned_position_count=0,
            max_positions=300,
            truncated=False,
            diagnostics=[],
        )

    monkeypatch.setattr(
        system_audit,
        "collect_position_fact_link_scan_report",
        fake_collect_position_fact_link_scan_report,
    )

    async def fake_okx_authoritative_sync_summary() -> dict[str, Any]:
        return {
            "status": "ok",
            "read_only": True,
            "audit_only": True,
            "okx_pull_available": True,
            "issue_count": 0,
            "repairable_count": 0,
            "manual_review_count": 0,
            "okx_fill_order_count": 2,
            "okx_position_count": 1,
            "apply_policy": {
                "can_write_database": False,
                "requires_allowlisted_apply": True,
                "requires_backup": True,
            },
        }

    monkeypatch.setattr(
        system_audit,
        "_okx_authoritative_sync_summary",
        fake_okx_authoritative_sync_summary,
    )

    card = await system_audit._okx_trade_fact_integrity_audit()
    ledger = system_audit._issue_ledger_from_cards([card])
    nodes = {node["key"]: node for node in system_audit._build_audit_nodes([card])}

    assert card["status"] == "critical"
    assert card["details"]["read_only"] is True
    assert card["details"]["live_repair_mutation"] is False
    assert card["details"]["okx_authoritative_sync"]["read_only"] is True
    assert card["details"]["okx_authoritative_sync"]["can_write_database"] is False
    assert card["details"]["okx_authoritative_sync"]["apply_policy"]["requires_backup"] is True
    assert card["details"]["position_fact_link_repair"]["candidate_link_count"] == 0
    assert card["details"]["position_fact_link_repair"]["max_positions"] == 300
    daily_report = card["details"]["daily_reconciliation_report"]
    assert daily_report["available"] is True
    assert daily_report["stale"] is False
    assert daily_report["can_open_new_entries"] is False
    assert daily_report["can_refresh_training"] is True
    assert daily_report["attention_buckets"]["entry"] == 1
    assert any(item["label"] == "Daily report" for item in card["evidence"])
    assert ledger["summary"] == {"fixed": 0, "unresolved": 1, "observing": 0, "total": 1}
    assert ledger["unresolved"][0]["key"] == "okx_trade_fact_integrity"
    assert nodes["okx_execution"]["display_status"] == "critical"
    assert nodes["position_sync"]["display_status"] == "critical"
    assert nodes["training_data"]["display_status"] == "critical"
    assert "okx_trade_fact_integrity" in nodes["okx_execution"]["card_keys"]
    assert "okx_trade_fact_integrity" in nodes["position_sync"]["card_keys"]
    assert "okx_trade_fact_integrity" in nodes["training_data"]["card_keys"]


@pytest.mark.asyncio
async def test_okx_trade_fact_integrity_warns_when_position_links_are_repairable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTradeFactIntegrityService:
        async def audit(self) -> dict[str, Any]:
            return {
                "read_only": True,
                "status": "ok",
                "checked_orders": 4,
                "checked_positions": 2,
                "issue_count": 0,
                "critical_count": 0,
                "warning_count": 0,
                "issues": [],
            }

    monkeypatch.setattr(
        system_audit,
        "OkxTradeFactIntegrityService",
        lambda **_kwargs: FakeTradeFactIntegrityService(),
    )

    async def fake_collect_position_fact_link_scan_report(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            lookback_days=14,
            candidate_link_count=1,
            repairable_count=1,
            manual_review_count=0,
            classification_counts={"repairable": 1, "manual_review": 0},
            scanned_position_count=1,
            max_positions=300,
            truncated=False,
            diagnostics=[
                {
                    "status": "repairable",
                    "reason": "deterministic_position_order_match",
                    "position_id": 10,
                }
            ],
        )

    monkeypatch.setattr(
        system_audit,
        "collect_position_fact_link_scan_report",
        fake_collect_position_fact_link_scan_report,
    )

    async def fake_okx_authoritative_sync_summary() -> dict[str, Any]:
        return {
            "status": "ok",
            "read_only": True,
            "audit_only": True,
            "okx_pull_available": True,
            "issue_count": 0,
            "repairable_count": 0,
            "manual_review_count": 0,
            "okx_fill_order_count": 0,
            "okx_position_count": 0,
            "apply_policy": {
                "can_write_database": False,
                "requires_allowlisted_apply": True,
                "requires_backup": True,
            },
        }

    monkeypatch.setattr(
        system_audit,
        "_okx_authoritative_sync_summary",
        fake_okx_authoritative_sync_summary,
    )
    monkeypatch.setattr(
        system_audit,
        "_load_trading_runtime_status_for_audit",
        lambda: {
            "available": True,
            "running": True,
            "heartbeat_age_seconds": 1.0,
            "okx_authoritative_sync": {
                "status": "ok",
                "last_error": None,
                "last_requires_attention_count": 0,
            },
        },
    )
    monkeypatch.setattr(
        system_audit,
        "_load_okx_daily_reconciliation_report_summary",
        lambda: {
            "available": True,
            "status": "warning",
            "stale": False,
            "requires_attention": False,
            "can_open_new_entries": True,
            "can_refresh_training": True,
            "entry_blocked": False,
            "training_blocked": False,
            "attention_buckets": {"entry": 0, "manual_review": 0, "training": 0},
        },
    )

    card = await system_audit._okx_trade_fact_integrity_audit()
    ledger = system_audit._issue_ledger_from_cards([card])

    assert card["status"] == "warning"
    assert card["details"]["position_fact_link_repair"]["repairable_count"] == 1
    assert card["details"]["position_fact_link_repair"]["diagnostics"][0]["position_id"] == 10
    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert "历史事实链接只读隔离" in ledger["observing"][0]["state_label"]


@pytest.mark.asyncio
@pytest.mark.parametrize("authoritative_observation_count", [0, 2])
async def test_okx_trade_fact_integrity_ignores_superseded_link_candidates(
    monkeypatch: pytest.MonkeyPatch,
    authoritative_observation_count: int,
) -> None:
    class FakeTradeFactIntegrityService:
        async def audit(self) -> dict[str, Any]:
            return {
                "read_only": True,
                "status": "ok",
                "checked_orders": 4,
                "checked_positions": 2,
                "issue_count": 2,
                "critical_count": 0,
                "warning_count": 0,
                "severity_counts": {"info": 2},
                "issues": [
                    {
                        "kind": "superseded_position_residual",
                        "severity": "info",
                        "position_id": 846,
                    },
                    {
                        "kind": "superseded_position_residual",
                        "severity": "info",
                        "position_id": 848,
                    },
                ],
            }

    monkeypatch.setattr(
        system_audit,
        "OkxTradeFactIntegrityService",
        lambda **_kwargs: FakeTradeFactIntegrityService(),
    )

    async def fake_collect_position_fact_link_scan_report(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            lookback_days=14,
            candidate_link_count=2,
            repairable_count=0,
            manual_review_count=2,
            classification_counts={"manual_review": 2},
            scanned_position_count=2,
            max_positions=300,
            truncated=False,
            diagnostics=[
                {"status": "manual_review", "position_id": 846},
                {"status": "manual_review", "position_id": 848},
            ],
        )

    monkeypatch.setattr(
        system_audit,
        "collect_position_fact_link_scan_report",
        fake_collect_position_fact_link_scan_report,
    )

    async def fake_okx_authoritative_sync_summary() -> dict[str, Any]:
        return {
            "status": "ok",
            "read_only": True,
            "audit_only": True,
            "okx_pull_available": True,
            "issue_count": authoritative_observation_count,
            "observation_count": authoritative_observation_count,
            "issues": [
                {
                    "kind": "local_order_verified_from_persisted_okx_fills",
                    "severity": "info",
                    "classification": "observation",
                    "exchange_order_id": str(index),
                }
                for index in range(authoritative_observation_count)
            ],
            "repairable_count": 0,
            "manual_review_count": 0,
            "okx_fill_order_count": 0,
            "okx_position_count": 0,
        }

    monkeypatch.setattr(
        system_audit,
        "_okx_authoritative_sync_summary",
        fake_okx_authoritative_sync_summary,
    )
    monkeypatch.setattr(
        system_audit,
        "_load_trading_runtime_status_for_audit",
        lambda: {
            "available": True,
            "running": True,
            "heartbeat_age_seconds": 1.0,
            "okx_authoritative_sync": {
                "status": "ok",
                "last_error": None,
                "last_requires_attention_count": 0,
            },
        },
    )
    monkeypatch.setattr(
        system_audit,
        "_load_okx_daily_reconciliation_report_summary",
        lambda: {
            "available": True,
            "status": "ok",
            "stale": False,
            "requires_attention": False,
            "can_open_new_entries": True,
            "can_refresh_training": True,
            "entry_blocked": False,
            "training_blocked": False,
            "attention_buckets": {},
        },
    )

    card = await system_audit._okx_trade_fact_integrity_audit()
    ledger = system_audit._issue_ledger_from_cards([card])

    assert card["status"] == "ok"
    assert card["details"]["unresolved_position_fact_link_candidate_count"] == 0
    assert ledger["summary"] == {"fixed": 1, "unresolved": 0, "observing": 0, "total": 1}


@pytest.mark.asyncio
async def test_okx_trade_fact_integrity_warns_on_authoritative_sync_issues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTradeFactIntegrityService:
        async def audit(self) -> dict[str, Any]:
            return {
                "read_only": True,
                "status": "ok",
                "checked_orders": 2,
                "checked_positions": 1,
                "issue_count": 0,
                "critical_count": 0,
                "warning_count": 0,
                "issues": [],
            }

    monkeypatch.setattr(
        system_audit,
        "OkxTradeFactIntegrityService",
        lambda **_kwargs: FakeTradeFactIntegrityService(),
    )

    async def fake_collect_position_fact_link_scan_report(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            lookback_days=14,
            candidate_link_count=0,
            repairable_count=0,
            manual_review_count=0,
            classification_counts={"repairable": 0, "manual_review": 0},
            scanned_position_count=0,
            max_positions=300,
            truncated=False,
            diagnostics=[],
        )

    async def fake_okx_authoritative_sync_summary() -> dict[str, Any]:
        return {
            "status": "critical",
            "read_only": True,
            "audit_only": True,
            "okx_pull_available": True,
            "issue_count": 1,
            "repairable_count": 0,
            "manual_review_count": 1,
            "okx_fill_order_count": 1,
            "okx_position_count": 1,
            "issues": [
                {
                    "kind": "okx_fill_missing_local_order",
                    "classification": "manual_review",
                    "severity": "critical",
                    "exchange_order_id": "okx-only-fill",
                }
            ],
            "apply_policy": {
                "can_write_database": False,
                "requires_allowlisted_apply": True,
                "requires_backup": True,
            },
        }

    monkeypatch.setattr(
        system_audit,
        "collect_position_fact_link_scan_report",
        fake_collect_position_fact_link_scan_report,
    )
    monkeypatch.setattr(
        system_audit,
        "_okx_authoritative_sync_summary",
        fake_okx_authoritative_sync_summary,
    )

    card = await system_audit._okx_trade_fact_integrity_audit()

    assert card["status"] == "warning"
    assert card["details"]["okx_authoritative_sync"]["issue_count"] == 1
    assert card["details"]["okx_authoritative_sync"]["can_write_database"] is False
    assert card["details"]["okx_authoritative_sync"]["live_repair_mutation"] is False
    assert any(item["label"] == "OKX API facts" for item in card["evidence"])


@pytest.mark.asyncio
async def test_okx_trade_fact_integrity_keeps_clean_runtime_ok_when_audit_pull_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTradeFactIntegrityService:
        async def audit(self) -> dict[str, Any]:
            return {
                "read_only": True,
                "status": "ok",
                "checked_orders": 4,
                "checked_positions": 2,
                "issue_count": 0,
                "critical_count": 0,
                "warning_count": 0,
                "issues": [],
            }

    monkeypatch.setattr(
        system_audit,
        "OkxTradeFactIntegrityService",
        lambda **_kwargs: FakeTradeFactIntegrityService(),
    )

    async def fake_collect_position_fact_link_scan_report(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            lookback_days=14,
            candidate_link_count=0,
            repairable_count=0,
            manual_review_count=0,
            classification_counts={},
            scanned_position_count=2,
            max_positions=300,
            truncated=False,
            diagnostics=[],
        )

    monkeypatch.setattr(
        system_audit,
        "collect_position_fact_link_scan_report",
        fake_collect_position_fact_link_scan_report,
    )

    async def fake_okx_authoritative_sync_summary() -> dict[str, Any]:
        return {
            "status": "warning",
            "read_only": True,
            "audit_only": True,
            "okx_pull_available": False,
            "error": "TimeoutError",
            "cache": {"hit": True, "age_seconds": 4.0, "ttl_seconds": 45.0},
            "issue_count": 0,
            "repairable_count": 0,
            "manual_review_count": 0,
            "okx_fill_order_count": 0,
            "okx_position_count": 0,
        }

    monkeypatch.setattr(
        system_audit,
        "_okx_authoritative_sync_summary",
        fake_okx_authoritative_sync_summary,
    )
    monkeypatch.setattr(
        system_audit,
        "_load_trading_runtime_status_for_audit",
        lambda: {
            "available": True,
            "running": True,
            "heartbeat_age_seconds": 1.0,
            "okx_authoritative_sync": {
                "status": "ok",
                "last_requires_attention_count": 0,
            },
        },
    )
    monkeypatch.setattr(
        system_audit,
        "_load_okx_daily_reconciliation_report_summary",
        lambda: {
            "available": True,
            "status": "ok",
            "stale": False,
            "requires_attention": False,
            "can_open_new_entries": True,
            "can_refresh_training": True,
            "entry_blocked": False,
            "training_blocked": False,
            "attention_buckets": {},
        },
    )

    card = await system_audit._okx_trade_fact_integrity_audit()

    assert card["status"] == "ok"
    assert card["details"]["authoritative_degraded_runtime_clean"] is True
    assert "运行态和日报已确认干净" in card["summary"]


@pytest.mark.asyncio
async def test_okx_trade_fact_integrity_surfaces_runtime_entry_gate_blocker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTradeFactIntegrityService:
        async def audit(self) -> dict[str, Any]:
            return {
                "read_only": True,
                "status": "ok",
                "checked_orders": 2,
                "checked_positions": 1,
                "issue_count": 0,
                "critical_count": 0,
                "warning_count": 0,
                "issues": [],
            }

    monkeypatch.setattr(
        system_audit,
        "OkxTradeFactIntegrityService",
        lambda **_kwargs: FakeTradeFactIntegrityService(),
    )

    async def fake_collect_position_fact_link_scan_report(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            lookback_days=14,
            candidate_link_count=0,
            repairable_count=0,
            manual_review_count=0,
            classification_counts={"repairable": 0, "manual_review": 0},
            scanned_position_count=0,
            max_positions=300,
            truncated=False,
            diagnostics=[],
        )

    async def fake_okx_authoritative_sync_summary() -> dict[str, Any]:
        return {
            "status": "ok",
            "read_only": True,
            "audit_only": True,
            "okx_pull_available": True,
            "issue_count": 0,
            "repairable_count": 0,
            "manual_review_count": 0,
            "okx_fill_order_count": 0,
            "okx_position_count": 0,
            "apply_policy": {
                "can_write_database": False,
                "requires_allowlisted_apply": True,
                "requires_backup": True,
            },
        }

    monkeypatch.setattr(
        system_audit,
        "collect_position_fact_link_scan_report",
        fake_collect_position_fact_link_scan_report,
    )
    monkeypatch.setattr(
        system_audit,
        "_okx_authoritative_sync_summary",
        fake_okx_authoritative_sync_summary,
    )
    monkeypatch.setattr(
        system_audit,
        "_load_trading_runtime_status_for_audit",
        lambda: {
            "available": True,
            "running": True,
            "heartbeat_age_seconds": 12.0,
            "okx_authoritative_sync": {
                "status": "stale",
                "last_error": None,
                "last_success_at": "2026-06-26T20:00:00+00:00",
                "last_failure_at": None,
                "last_result_count": 2,
                "last_result_kinds": {
                    "missing_exchange_position_without_close_fill": 1,
                },
                "last_requires_attention_count": 0,
                "last_samples": [
                    {
                        "kind": "missing_exchange_position_without_close_fill",
                        "symbol": "SPK/USDT",
                        "side": "short",
                        "requires_attention": True,
                        "note": "waiting for OKX close fill",
                    }
                ],
                "source": "okx_private_api_current_positions",
            },
        },
    )

    card = await system_audit._okx_trade_fact_integrity_audit()

    runtime_gate = card["details"]["runtime_okx_entry_gate"]
    assert card["status"] == "warning"
    assert "阻断新开仓" in card["summary"]
    assert runtime_gate["entry_blocked"] is True
    assert runtime_gate["blocker"] == "okx_authoritative_sync_unhealthy"
    assert runtime_gate["status"] == "stale"
    assert runtime_gate["last_samples"][0]["symbol"] == "SPK/USDT"
    assert any(
        item["label"] == "Entry blocked" and item["value"] is True for item in card["evidence"]
    )
    assert any("只允许平仓" in action for action in card["next_actions"])


@pytest.mark.parametrize(
    ("sync_status", "sync_evidence", "expected_blocked"),
    [
        ("ok", {}, False),
        ("pending", {}, True),
        ("error", {}, True),
        ("unknown", {}, True),
        ("warning", {}, True),
        ("stale", {}, True),
        ("degraded", {}, True),
        (
            "degraded",
            {
                "fresh_success_available": True,
                "last_failure_covered_by_fresh_success": True,
            },
            False,
        ),
        (
            "degraded",
            {
                "fresh_success_available": True,
                "last_failure_covered_by_fresh_success": False,
            },
            True,
        ),
        (
            "degraded",
            {
                "fresh_success_available": False,
                "last_failure_covered_by_fresh_success": True,
            },
            True,
        ),
    ],
)
def test_okx_runtime_entry_gate_matches_trading_service_sync_blocker(
    sync_status: str,
    sync_evidence: dict[str, Any],
    expected_blocked: bool,
) -> None:
    from services.trading_service import TradingService

    sync = {
        "status": sync_status,
        "last_requires_attention_count": 0,
        "source": "okx_private_api_current_positions",
        **sync_evidence,
    }
    runtime = {
        "available": True,
        "running": True,
        "heartbeat_age_seconds": 1.0,
        "decision_interval": 30,
        "okx_authoritative_sync": sync,
    }
    gate = system_audit._okx_runtime_entry_gate_summary(runtime)
    service_reason = TradingService._okx_authoritative_sync_entry_block_reason(
        SimpleNamespace(_okx_authoritative_sync_status_payload=lambda _now=None: sync)
    )

    assert gate["entry_blocked"] is expected_blocked
    assert (service_reason is not None) is expected_blocked


def test_okx_runtime_entry_gate_blocks_inactive_runtime() -> None:
    gate = system_audit._okx_runtime_entry_gate_summary(
        {
            "available": True,
            "running": False,
            "heartbeat_age_seconds": 5.0,
            "decision_interval": 30,
            "okx_authoritative_sync": {
                "status": "ok",
                "last_requires_attention_count": 0,
                "source": "okx_private_api_current_positions",
            },
        }
    )

    assert gate["entry_blocked"] is True
    assert gate["status"] == "runtime_inactive"
    assert gate["sync_status"] == "ok"
    assert gate["blocker"] == "trading_runtime_inactive"
    assert "交易运行时未运行" in gate["reason"]
    assert gate["heartbeat_fresh_limit_seconds"] == 180.0


def test_okx_daily_reconciliation_report_summary_marks_stale(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    _patch_okx_daily_report_path(
        monkeypatch,
        tmp_path,
        {
            "status": "ok",
            "generated_at": datetime(2026, 6, 20, tzinfo=UTC).isoformat(),
            "requires_attention": False,
            "can_open_new_entries": True,
            "can_refresh_training": True,
            "operational_gates": {
                "entry_blocked": False,
                "training_blocked": False,
                "attention_buckets": {"entry": 0, "training": 0, "manual_review": 0},
            },
            "issue_ledger": {"summary": {"fixed": 4, "observing": 0, "unresolved": 0, "total": 4}},
        },
    )
    monkeypatch.setattr(
        system_audit,
        "_now",
        lambda: datetime(2026, 6, 27, tzinfo=UTC),
    )

    report = system_audit._load_okx_daily_reconciliation_report_summary()

    assert report["available"] is True
    assert report["status"] == "ok"
    assert report["stale"] is True
    assert report["can_open_new_entries"] is True
    assert report["can_refresh_training"] is True
    assert report["issue_ledger_summary"]["unresolved"] == 0


def test_okx_runtime_entry_gate_blocks_stale_runtime_heartbeat() -> None:
    gate = system_audit._okx_runtime_entry_gate_summary(
        {
            "available": True,
            "running": True,
            "heartbeat_age_seconds": 600.0,
            "decision_interval": 30,
            "okx_authoritative_sync": {
                "status": "ok",
                "last_requires_attention_count": 0,
                "source": "okx_private_api_current_positions",
            },
        }
    )

    assert gate["entry_blocked"] is True
    assert gate["status"] == "runtime_heartbeat_stale"
    assert gate["sync_status"] == "ok"
    assert gate["blocker"] == "trading_runtime_heartbeat_stale"
    assert "心跳已过期" in gate["reason"]
    assert gate["heartbeat_fresh_limit_seconds"] == 180.0


def test_issue_ledger_treats_runtime_only_okx_entry_block_as_observing() -> None:
    card = system_audit._audit_card(
        "okx_trade_fact_integrity",
        "OKX trade fact integrity",
        "warning",
        "Trading runtime is intentionally inactive; new entries are blocked.",
        details={
            "issue_count": 0,
            "critical_count": 0,
            "position_fact_link_repair": {"candidate_link_count": 0},
            "okx_authoritative_sync": {"issue_count": 0},
            "runtime_okx_entry_gate": {
                "entry_blocked": True,
                "blocker": "trading_runtime_inactive",
                "status": "runtime_inactive",
                "sync_status": "ok",
            },
        },
    )

    ledger = system_audit._issue_ledger_from_cards([card])

    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert ledger["observing"][0]["key"] == "okx_trade_fact_integrity"


def test_system_audit_summary_uses_ledger_state_for_current_problem_counts() -> None:
    cards = [
        system_audit._audit_card(
            "phase3_go_no_go",
            "Phase 3 fee-after return gate",
            "critical",
            "Profitability evidence has not passed.",
            details={
                "status": "no_go",
                "ready": False,
                "blockers": [{"code": "model_profit_factor_below_unity"}],
                "summary": {
                    "current_contract_violation_count": 0,
                    "position_economics_incomplete_count": 0,
                    "executed_dynamic_exit_contract_gap_count": 0,
                    "okx_unresolved_count": 0,
                },
            },
        ),
        system_audit._audit_card(
            "model_training",
            "Model training",
            "warning",
            "Model remains under observation.",
            details={"observing": True, "hard_failure": False},
        ),
        system_audit._audit_card(
            "trade_loop",
            "Trade loop",
            "ok",
            "Trade loop is healthy.",
        ),
    ]
    ledger = system_audit._issue_ledger_from_cards(cards)

    summary = system_audit._system_audit_summary(
        cards,
        system_audit._root_cause_findings(cards),
        system_audit._build_audit_nodes(cards),
        ledger,
    )

    assert summary["unresolved"] == 0
    assert summary["observing"] == 2
    assert summary["fixed"] == 1
    assert summary["raw_critical"] == 1
    assert summary["raw_warning"] == 1
    assert summary["raw_ok"] == 1


def test_phase3_profitability_gate_is_observing_when_runtime_contracts_are_clean() -> None:
    card = system_audit._audit_card(
        "phase3_go_no_go",
        "Phase 3 fee-after return gate",
        "critical",
        "Profitability evidence has not passed.",
        details={
            "status": "no_go",
            "ready": False,
            "blockers": [
                {"code": "local_ml_not_live_ready"},
                {"code": "model_profit_factor_below_unity"},
            ],
            "summary": {
                "current_contract_violation_count": 0,
                "position_economics_incomplete_count": 0,
                "executed_dynamic_exit_contract_gap_count": 0,
            },
        },
    )

    ledger = system_audit._issue_ledger_from_cards([card])

    assert ledger["summary"] == {"fixed": 0, "unresolved": 0, "observing": 1, "total": 1}
    assert ledger["observing"][0]["key"] == "phase3_go_no_go"


def test_phase3_gate_remains_unresolved_when_position_contract_is_incomplete() -> None:
    card = system_audit._audit_card(
        "phase3_go_no_go",
        "Phase 3 fee-after return gate",
        "critical",
        "Runtime contract is incomplete.",
        details={
            "status": "no_go",
            "ready": False,
            "blockers": [
                {"code": "position_economics_or_exit_contract_gap"},
                {"code": "model_profit_factor_below_unity"},
            ],
            "summary": {"position_economics_incomplete_count": 1},
        },
    )

    ledger = system_audit._issue_ledger_from_cards([card])

    assert ledger["summary"]["unresolved"] == 1
    assert ledger["unresolved"][0]["key"] == "phase3_go_no_go"


@pytest.mark.asyncio
async def test_position_price_integrity_reports_unmatched_okx_and_local_positions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'position-price-integrity.db').as_posix()}",
    )
    await init_db()

    class FakeExecutor:
        async def get_positions_strict(self) -> list[dict[str, Any]]:
            return [
                {
                    "symbol": "BTC/USDT:USDT",
                    "side": "long",
                    "contracts": 1.0,
                    "markPrice": 110.0,
                    "entryPrice": 100.0,
                    "info": {
                        "instId": "BTC-USDT-SWAP",
                        "pos": "1",
                        "ctVal": "1",
                        "avgPx": "100",
                        "markPx": "110",
                        "upl": "10",
                    },
                },
                {
                    "symbol": "ETH/USDT:USDT",
                    "side": "net",
                    "contracts": 2.0,
                    "markPrice": 90.0,
                    "entryPrice": 100.0,
                    "info": {
                        "instId": "ETH-USDT-SWAP",
                        "posSide": "net",
                        "pos": "-2",
                        "ctVal": "1",
                        "avgPx": "100",
                        "markPx": "90",
                        "upl": "20",
                    },
                },
            ]

    def fake_executor(mode: str) -> FakeExecutor | None:
        return FakeExecutor() if mode == "paper" else None

    monkeypatch.setattr(
        dashboard_api,
        "_dashboard_okx_executor_for_mode",
        fake_executor,
    )
    now = datetime(2026, 6, 26, tzinfo=UTC)
    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    Position(
                        model_name="ensemble_trader",
                        execution_mode="paper",
                        symbol="BTC/USDT",
                        side="long",
                        quantity=1.0,
                        entry_price=100.0,
                        current_price=100.0,
                        unrealized_pnl=0.0,
                        realized_pnl=0.0,
                        is_open=True,
                        created_at=now,
                    ),
                    Position(
                        model_name="ensemble_trader",
                        execution_mode="paper",
                        symbol="SOL/USDT",
                        side="long",
                        quantity=3.0,
                        entry_price=50.0,
                        current_price=52.0,
                        unrealized_pnl=6.0,
                        realized_pnl=0.0,
                        is_open=True,
                        created_at=now,
                    ),
                ]
            )
        card = await system_audit._position_price_integrity_audit()
    finally:
        await close_db()

    details = card["details"]
    root = details["root_cause_summary"]
    assert card["status"] == "critical"
    assert root["status"] == "dirty"
    assert root["mismatch_count"] == 3
    assert root["split_count"] == 1
    assert root["local_only_count"] == 1
    assert root["exchange_only_count"] == 1
    assert root["root_cause_counts"]["mark_price_mismatch"] == 1
    assert root["root_cause_counts"]["local_open_position_missing_on_okx"] == 1
    assert root["root_cause_counts"]["okx_open_position_missing_locally"] == 1
    assert root["read_only"] is True
    assert root["live_repair_mutation"] is False
    assert details["splits"][0]["symbol"] == "BTC/USDT"
    assert details["splits"][0]["okx_side_inference"] == "ccxt_side"
    assert details["local_only_positions"][0]["symbol"] == "SOL/USDT"
    assert details["exchange_only_positions"][0]["symbol"] == "ETH/USDT"
    assert details["exchange_only_positions"][0]["okx_pos_side"] == "net"
    assert details["exchange_only_positions"][0]["okx_raw_pos"] == "-2"
    assert details["exchange_only_positions"][0]["okx_signed_position_size"] == -2.0
    assert details["exchange_only_positions"][0]["okx_side_inference"] == "okx_net_signed_pos"
    assert details["okx_pos_side_counts"]["net"] == 1
    assert details["okx_side_inference_counts"]["okx_net_signed_pos"] == 1
    assert details["read_only"] is True
    assert details["live_repair_mutation"] is False


@pytest.mark.asyncio
async def test_position_price_integrity_treats_authoritative_sync_grace_as_pending(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'position-price-pending.db').as_posix()}",
    )
    await init_db()

    class FakeExecutor:
        async def get_positions_strict(self) -> list[dict[str, Any]]:
            return [
                {
                    "symbol": "ETH/USDT:USDT",
                    "side": "short",
                    "contracts": 2.0,
                    "markPrice": 90.0,
                    "entryPrice": 100.0,
                    "info": {
                        "instId": "ETH-USDT-SWAP",
                        "posSide": "short",
                        "pos": "-2",
                        "ctVal": "1",
                        "avgPx": "100",
                        "markPx": "90",
                        "upl": "20",
                    },
                }
            ]

    monkeypatch.setattr(
        dashboard_api,
        "_dashboard_okx_executor_for_mode",
        lambda mode: FakeExecutor() if mode == "paper" else None,
    )
    monkeypatch.setattr(
        system_audit,
        "_okx_authoritative_sync_cache",
        (
            system_audit._now(),
            {
                "mode": "paper",
                "observations": [
                    {
                        "kind": "local_position_pending_okx_close_sync",
                        "symbol": "BTC/USDT",
                        "side": "long",
                    },
                    {
                        "kind": "okx_open_position_pending_local_sync",
                        "symbol": "ETH/USDT",
                        "side": "short",
                    },
                ],
            },
        ),
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Position(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="long",
                    quantity=1.0,
                    entry_price=100.0,
                    current_price=100.0,
                    unrealized_pnl=0.0,
                    realized_pnl=0.0,
                    is_open=True,
                    created_at=datetime.now(UTC),
                )
            )

        card = await system_audit._position_price_integrity_audit()
    finally:
        await close_db()

    details = card["details"]
    root = details["root_cause_summary"]
    assert card["status"] == "ok"
    assert root["status"] == "synchronizing"
    assert root["mismatch_count"] == 0
    assert root["pending_sync_count"] == 2
    assert details["pending_local_only_positions"][0]["symbol"] == "BTC/USDT"
    assert details["pending_exchange_only_positions"][0]["symbol"] == "ETH/USDT"


def test_audit_nodes_use_issue_state_for_display_status() -> None:
    cards = [
        system_audit._audit_card(
            "strategy_closed_loop",
            "Strategy closed loop",
            "critical",
            "Historical weak entries were found, but the current window is clean.",
            details={
                "current_runtime_window": {"historical_legacy_issues": True},
                "diagnostics": {
                    "current_weak_executed": False,
                    "current_no_high_quality_entries": False,
                    "current_fast_loss_cluster": False,
                    "current_ml_not_effective": False,
                    "shadow_only_executed": False,
                    "executed_without_order": False,
                },
            },
        ),
        system_audit._audit_card(
            "trade_loop",
            "Trade loop",
            "critical",
            "Runtime loop is stuck.",
        ),
        system_audit._audit_card(
            "strategy_gate_contract",
            "Strategy gate contract",
            "ok",
            "Gate contract is healthy.",
        ),
    ]

    nodes = {node["key"]: node for node in system_audit._build_audit_nodes(cards)}

    assert nodes["strategy_closed_loop"]["status"] == "critical"
    assert nodes["strategy_closed_loop"]["state"] == "observing"
    assert nodes["strategy_closed_loop"]["display_status"] == "warning"
    assert nodes["runtime_loop"]["state"] == "unresolved"
    assert nodes["runtime_loop"]["display_status"] == "critical"
    assert nodes["strategy_gate_contract"]["state"] == "fixed"
    assert nodes["strategy_gate_contract"]["display_status"] == "ok"


def test_latest_audit_snapshot_serializes_nested_datetimes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setattr(system_audit.settings, "_data_dir", tmp_path, raising=False)
    checked_at = datetime(2026, 7, 11, 10, 0, tzinfo=UTC)
    payload = {
        "status": "ok",
        "checked_at": checked_at.isoformat(),
        "cards": [{"details": {"settlement_synced_at": checked_at}}],
    }

    system_audit._store_latest_audit_snapshot(payload)
    loaded = system_audit._load_latest_audit_snapshot()

    assert loaded is not None
    loaded_at, loaded_payload = loaded
    assert loaded_at == checked_at
    assert loaded_payload["cards"][0]["details"]["settlement_synced_at"] == (checked_at.isoformat())


def test_optional_cloud_model_failure_is_not_local_ml_critical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        system_audit.settings, "high_risk_review_model", "deepseek-v4.1-flash-expires"
    )
    monkeypatch.setattr(
        system_audit.settings,
        "high_risk_review_api_base",
        "https://tengsuan.xiweinet.com/v1",
    )

    assert system_audit._is_optional_cloud_model_row(
        {
            "model": "deepseek-v4.1-flash-expires",
            "api_base": "https://tengsuan.xiweinet.com/v1",
            "status_code": 401,
        }
    )
    assert not system_audit._is_optional_cloud_model_row(
        {
            "model": "qwen3.8-27b",
            "api_base": "http://127.0.0.1:18000/v1",
            "name": "decision_maker",
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_state",
    [
        {
            "state": "failed",
            "last_result": {"reason": "error", "trained": False, "error": "statement timeout"},
        },
        {"state": "skipped", "last_result": {"reason": "timeout", "trained": False}},
        {"state": "interrupted", "last_result": {}},
        {"state": "resource_blocked", "last_error": "MemoryError", "last_result": {}},
        {"state": "running", "training_timeout_exceeded": True, "last_result": {}},
    ],
)
async def test_model_training_failed_models_are_unresolved_until_recovery(monkeypatch, model_state):
    async def data_status():
        return {
            "status": "ok",
            "training": {"local_ai_tools": {"available": True, "status": "ready"}},
            "sources": [],
        }

    async def runtime_status():
        return (
            {"ai_models": [], "local_ai_tools": {"available": True, "configured": True}},
            1,
            False,
        )

    monkeypatch.setattr(system_audit, "_data_collection_status_for_audit", data_status)
    monkeypatch.setattr(system_audit, "_probe_platform_runtime_with_retry", runtime_status)
    monkeypatch.setattr(
        system_audit, "_specialist_shadow_latest_report", lambda: {"available": True}
    )
    _patch_historical_trade_fact_audit(monkeypatch)
    _patch_artifact_retirement_audit(monkeypatch)
    current = {
        "status": "ok",
        "models": {"local_ai_profit_prediction": dict(model_state)},
        "schedulers": {},
    }
    monkeypatch.setattr(system_audit.MODEL_TRAINING_STATE_STORE, "read", lambda: current)

    card = await system_audit._model_training_audit()
    assert card["status"] == "warning"
    assert "自动训练存在未恢复错误" in card["summary"]
    assert card["details"]["hard_failure"] is True
    assert card["details"]["observing"] is False
    assert card["details"]["training_failure_models"][0]["model"] == "local_ai_profit_prediction"
    summary = card["details"]["local_ai_tools"]["training_scheduler_summary"]
    assert summary["failed_model_count"] == 1
    assert system_audit._issue_ledger_from_cards([card])["summary"]["unresolved"] == 1

    # A completed but rejected challenger is a successful evaluation.
    current["models"]["local_ai_profit_prediction"] = {
        "state": "succeeded",
        "last_error": None,
        "last_result": {"reason": "trained_challenger_rejected", "trained": True},
    }
    recovered = await system_audit._model_training_audit()
    assert recovered["status"] == "ok"
    assert recovered["details"]["training_failure_models"] == []
    assert recovered["details"]["hard_failure"] is False
    assert system_audit._issue_ledger_from_cards([recovered])["summary"]["unresolved"] == 0

    # Historical errors do not survive a current healthy cadence check.
    current["models"]["local_ai_profit_prediction"] = {
        "state": "skipped",
        "last_error": None,
        "last_training_attempt_error": "old statement timeout",
        "resource_failure_count": 1,
        "last_result": {"reason": "not_due", "trained": False},
    }
    waiting = await system_audit._model_training_audit()
    assert waiting["status"] == "ok"
    assert waiting["details"]["training_failure_models"] == []
