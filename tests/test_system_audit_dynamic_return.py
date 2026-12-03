from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import pytest

from services.ml_prediction_contract import ENTRY_COHORT_VERSION, PREDICTION_SCORE_POLICY_VERSION
from services.trade_execution_contract import summarize_trade_execution_contract
from web_dashboard.api import system_audit

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_safe_trade_execution_policy_removes_retired_paper_gate_labels() -> None:
    report = system_audit._safe_trade_execution_contract_report(
        {
            "policy": {
                "paper_exploration_live_permission": False,
                "entry_requires_positive_return_lcb": True,
            }
        }
    )

    policy = report["policy"]
    assert "paper_exploration_live_permission" not in policy
    assert "entry_requires_positive_return_lcb" not in policy
    assert policy["paper_entry_requires_model_promotion"] is False
    assert policy["live_entry_requires_positive_return_lcb"] is True


def test_local_ml_profit_quality_details_exposes_side_specific_evidence() -> None:
    # Go/no-go must see the local ML artifact's own metrics, not the legacy
    # local_ai_tools bundle promotion flag.
    details = system_audit._local_ml_profit_quality_details(
        local_ml_status={
            "available": True,
            "status": "degraded",
            "artifact_version": "20261108T165428250368Z-a19e748c",
            "live_ml_ready": False,
            "paper_model_eligible": False,
            "entry_return_evaluation": {
                "version": ENTRY_COHORT_VERSION,
                "prediction_score_policy_version": PREDICTION_SCORE_POLICY_VERSION,
                "sides": {
                    "long": {"count": 4, "profit_factor": 0.2939, "return_lcb_pct": -2.0421},
                    "short": {"count": 4, "profit_factor": 0.6222, "return_lcb_pct": -3.9919},
                },
                "portfolio": {"count": 8, "profit_factor": 0.45805, "return_lcb_pct": -3.0},
            },
            "readiness": {
                "state": "degraded",
                "blocking_reasons": [
                    {"code": "long_top_profit_factor_not_above_one"},
                ],
                "metrics": {
                    "top_long_profit_factor": 0.2939,
                    "top_long_return_lcb_pct": -2.0421,
                    "top_long_avg_return_pct": -1.0188,
                    "top_short_profit_factor": 0.6222,
                    "top_short_return_lcb_pct": -3.9919,
                    "top_short_avg_return_pct": -1.3916,
                },
            },
            "walk_forward_report": {
                "status": "complete",
                "stable": False,
                "primary_horizon_minutes": 240,
            },
        },
        model_registry={"models": []},
    )

    assert details["model_id"] == "local_ml_profit_quality"
    assert details["live_ml_ready"] is False
    assert details["fallback_used"] is True
    assert details["side_profit_factors"] == {"long": 0.2939, "short": 0.6222}
    assert details["side_return_lcb_pct"] == {"long": -2.0421, "short": -3.9919}
    assert details["profit_factor"] == 0.45805
    assert details["prediction_score_policy_version"] == PREDICTION_SCORE_POLICY_VERSION
    assert details["portfolio"]["count"] == 8
    assert details["evaluated_horizon_minutes"] == 240
    assert details["blocking_reasons"] == ["long_top_profit_factor_not_above_one"]


def test_local_ml_profit_quality_details_ignores_legacy_bundle_metrics() -> None:
    details = system_audit._local_ml_profit_quality_details(
        local_ml_status={
            "available": True,
            "status": "degraded",
            "readiness": {
                "state": "degraded",
                "metrics": {
                    "top_long_profit_factor": 0.5,
                    "top_short_profit_factor": 0.4,
                },
            },
        },
        model_registry={
            "models": [
                {
                    "model_id": "local_ml_profit_quality",
                    "lifecycle": "promotion_blocked",
                    "quality_state": "degraded",
                }
            ]
        },
    )

    assert details["registry_lifecycle"] == "promotion_blocked"
    assert details["profit_factor"] is None
    assert details["ranking_diagnostics"]["top_short_profit_factor"] == 0.4


def test_dashboard_policy_cannot_drift_from_execution_policy() -> None:
    canonical = summarize_trade_execution_contract([])["policy"]
    stale = {"policy": {"paper_quality_observation_allows_non_positive_return_lcb": False}}

    projected = system_audit._safe_trade_execution_contract_report(stale)

    assert projected["policy"] == canonical
    assert stale["policy"]["paper_quality_observation_allows_non_positive_return_lcb"] is False
    assert canonical["paper_training_entry_is_shadow_only"] is False
    assert canonical["paper_training_entry_authorizes_normal_entry"] is True
    assert canonical["paper_training_entry_is_bounded_paper_only"] is True
    assert canonical["paper_training_entry_requires_positive_return_lcb"] is True
    assert canonical["paper_training_entry_allows_non_positive_return_lcb"] is False
    assert canonical["paper_training_entry_requires_finite_downside_stress"] is True
    assert canonical["paper_training_entry_production_permission"] is False
    assert canonical["paper_training_entry_single_trade_risk_fraction"] == pytest.approx(
        0.0005
    )
    assert canonical["paper_training_entry_portfolio_risk_fraction"] is None
    assert canonical["paper_training_entry_uses_normal_paper_risk_budget"] is False
    assert canonical["paper_training_entry_portfolio_risk_limit_applied"] is False


def test_removed_fixed_policy_and_global_fallback_tokens_cannot_return_to_production() -> None:
    forbidden = {
        "max_position_pct",
        "max_daily_loss_pct",
        "hard_stop_loss_pct",
        "max_open_positions_per_model",
        "max_same_symbol_positions_per_side",
        "max_total_margin_pct",
        "execution_account_max_loss_pct",
        "execution_account_max_loss_usdt",
        "shadow_memory_min_return_pct",
        "training_shadow_sample_limit",
        "training_trade_sample_limit",
        "training_sequence_sample_limit",
        "training_text_sample_limit",
        "MIN_TIMESERIES_SEQUENCE_LENGTH",
        "PROFIT_PROTECTION_MIN_NET_USDT",
        "AUTO_TRADE_MIN_NOTIONAL_24H",
        "AUTO_TRADE_MIN_VOLUME_RATIO",
        "AUTO_TRADE_MAX_VOLATILITY_20",
        "AUTO_TRADE_MAX_ABS_CHANGE_24H",
        "ABNORMAL_WICK_TAIL_RISK_MAX_PCT",
        "ai_market_fast_prefilter_enabled",
        "ai_market_fast_prefilter_min_expected_return_pct",
        "ai_market_fast_prefilter_max_loss_probability",
        "DEFAULT_MIN_CREATED_SHADOW_SAMPLES",
        "DEFAULT_MIN_COMPLETED_SHADOW_SAMPLES",
        "min_created_shadow_samples",
        "min_completed_shadow_samples",
        "max_open_positions: int | None",
        "OLD_TAKEOVER",
        "old_takeover",
        "temporary_old_server_takeover_allowed",
        "temporary_old_server_role",
        "ATTACHED_PROTECTION_MIN_STOP_PCT",
        "ATTACHED_PROTECTION_MIN_TAKE_PROFIT_PCT",
        "ATTACHED_PROTECTION_MIN_TRIGGER_GAP_PCT",
        "fee_after_sample_floor_not_met",
        "strategy_learning_min_trade_count_target",
        "vector_memory_min_score",
        "VECTOR_MEMORY_MIN_SCORE",
        "old_model_server_fast_fallback",
        "sync_legacy_local_ai_tools_key",
        "deploy_old_model_server_takeover",
        "switch_model_server_profile",
        "load_local_ai_tools_api_key_from_model_server",
        "_REMOTE_LOCAL_AI_TOOLS_KEY_COMMAND",
        "MODEL_SERVER_ACTIVE_PROFILE",
        "OLD_PROFILE_FILENAME",
        "_load_old_server_info",
        "expert_memory_per_prompt",
        "expert_memory_limit",
        "memory_limit_provider",
        "_is_auto_tradeable_feature",
        "_is_auto_analysis_candidate_feature",
    }
    removed_settings = re.compile(
        r"settings\.(?:ai_api_key|ai_api_base|ai_model|okx_api_key|okx_api_secret|okx_passphrase)\b"
    )
    roots = (
        "config",
        "ai_brain",
        "services",
        "risk_manager",
        "executor",
        "web_dashboard/api",
        "scripts",
    )
    violations: list[str] = []
    for root in roots:
        for path in (PROJECT_ROOT / root).rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            for token in forbidden:
                if token in source:
                    violations.append(f"{path.relative_to(PROJECT_ROOT)}:{token}")
            if removed_settings.search(source):
                violations.append(f"{path.relative_to(PROJECT_ROOT)}:removed_global_setting")

    assert violations == []


def test_specialist_promotion_evaluation_cannot_reintroduce_fixed_row_limits() -> None:
    service_source = (PROJECT_ROOT / "services/specialist_shadow_evaluation.py").read_text(
        encoding="utf-8"
    )
    runner_source = (PROJECT_ROOT / "scripts/run_specialist_shadow_evaluation.py").read_text(
        encoding="utf-8"
    )
    timer_source = (
        PROJECT_ROOT / "scripts/install_specialist_shadow_evaluation_timer.py"
    ).read_text(encoding="utf-8")

    assert "DEFAULT_LIMIT" not in service_source
    # Bounded pagination is required for a responsive refresh; fixed operator
    # row-limit controls remain forbidden.
    assert ".limit(DEFAULT_LIMIT)" not in service_source
    assert "--authoritative-limit" not in runner_source
    assert "--limit" not in runner_source
    assert "--limit" not in timer_source


def test_training_pipelines_cannot_reintroduce_sample_limit_controls() -> None:
    sources = [
        (PROJECT_ROOT / path).read_text(encoding="utf-8")
        for path in (
            "scripts/train_local_ai_tools_models.py",
            "scripts/train_ml_signal_model.py",
            "scripts/evaluate_ml_training_windows.py",
            "scripts/finquant_expert_lora_training.py",
            "scripts/run_phase3_rebuild_preflight.py",
        )
    ]
    forbidden = (
        "--shadow-limit",
        "--trade-limit",
        "--sequence-limit",
        "--text-limit",
        "--memory-limit",
        "--max-samples",
        'parser.add_argument("--limit"',
        "shadow_limit",
        "trade_limit",
        "sequence_limit",
        "text_limit",
        "memory_limit",
        "max_samples",
        "candidate_multiplier",
    )

    assert [token for source in sources for token in forbidden if token in source] == []


def test_win_rate_accuracy_and_auc_remain_diagnostic_only() -> None:
    decision_roots = (
        PROJECT_ROOT / "ai_brain",
        PROJECT_ROOT / "services",
        PROJECT_ROOT / "risk_manager",
        PROJECT_ROOT / "executor",
    )
    violations: list[str] = []
    metric_names = ("win_rate", "accuracy", "auc", "pr_auc")
    for root in decision_roots:
        for path in root.rglob("*.py"):
            tree = compile(path.read_text(encoding="utf-8"), str(path), "exec", ast.PyCF_ONLY_AST)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)):
                    continue
                condition = ast.unparse(node.test).lower()
                if any(name in condition for name in metric_names):
                    violations.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}:{condition}")

    assert violations == []


def test_model_server_env_routes_are_generically_purged() -> None:
    source = (PROJECT_ROOT / "scripts/sync_to_online_server.py").read_text(encoding="utf-8")

    assert "MODEL_SERVER_ACTIVE_PROFILE" not in source
    assert "startswith('MODEL_SERVER_')" in source
    assert "old_model_server_fast_fallback" not in source


def _required_go_no_go_cards() -> list[dict[str, Any]]:
    return [
        {"key": "okx_trade_fact_integrity", "status": "ok", "details": {}},
        {
            "key": "trade_execution_contract",
            "status": "ok",
            "details": {
                "report_available": True,
                "policy": {
                    "paper_entry_requires_model_promotion": False,
                    "paper_entry_requires_historical_fee_after_quality_permission": True,
                    "paper_normal_entry_requires_positive_return_lcb": True,
                    "paper_validated_entry_requires_positive_return_lcb": True,
                    "paper_downside_return_is_sizing_stress": True,
                    "paper_quality_observation_requires_positive_expected_net_return": True,
                    "paper_quality_observation_requires_positive_return_lcb": False,
                    "paper_quality_observation_allows_non_positive_return_lcb": True,
                    "paper_quality_observation_is_shadow_only": True,
                    "paper_quality_observation_authorizes_normal_entry": False,
                    "paper_training_entry_is_bounded_paper_only": True,
                    "paper_training_entry_authorizes_normal_entry": True,
                    "paper_training_entry_requires_positive_size_aware_net_return": True,
                    "paper_training_entry_requires_positive_return_lcb": True,
                    "paper_training_entry_allows_non_positive_return_lcb": False,
                    "paper_training_entry_requires_finite_downside_stress": True,
                    "paper_training_entry_allows_non_positive_fee_after_return": False,
                    "paper_training_entry_is_shadow_only": False,
                    "paper_training_entry_production_permission": False,
                    "paper_training_entry_single_trade_risk_fraction": 0.0005,
                    "paper_training_entry_uses_normal_paper_risk_budget": False,
                    "paper_training_entry_portfolio_risk_limit_applied": False,
                    "paper_training_entry_portfolio_risk_fraction": None,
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
                "summary": {"contract_violation_count": 0},
            },
        },
        {
            "key": "position_capacity_release",
            "status": "ok",
            "details": {
                "policy": {"strategy_learning_cannot_expand_capacity": True},
                "position_economics_incomplete_count": 0,
                "executed_dynamic_exit_contract_gap_count": 0,
            },
        },
        {
            "key": "model_training",
            "status": "ok",
            "details": {"optimization_target": "net_return_after_all_cost_pct"},
        },
        {"key": "phase3_model_server_readiness", "status": "ok", "details": {}},
    ]


@pytest.mark.asyncio
async def test_trade_execution_contract_audit_is_critical_for_executed_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeService:
        async def report(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "audit_only": False,
                "read_only": False,
                "live_entry_mutation": True,
                "live_exit_mutation": True,
                "can_bypass_risk_controls": True,
                "summary": {
                    "executed_entry_count": 1,
                    "entry_contract_ready_count": 0,
                    "executed_exit_count": 0,
                    "exit_contract_ready_count": 0,
                    "contract_violation_count": 1,
                    "realized_net_pnl_usdt": -2.0,
                },
                "violations": [{"reason": "entry_return_contract_incomplete"}],
            }

    monkeypatch.setattr(system_audit, "TradeExecutionContractService", FakeService)

    card = await system_audit._trade_execution_contract_audit()

    assert card["status"] == "critical"
    assert card["details"]["audit_only"] is True
    assert card["details"]["read_only"] is True
    assert card["details"]["live_entry_mutation"] is False
    assert card["details"]["can_bypass_risk_controls"] is False


@pytest.mark.asyncio
async def test_shadow_missed_opportunity_audit_never_authorizes_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeService:
        async def report(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "summary": {
                    "completed_count": 4,
                    "missed_count": 2,
                    "observe_only_count": 1,
                    "executed_return_contract_gap_count": 1,
                },
                "return_observations": [{"symbol": "BTC/USDT", "side": "long"}],
                "executed_return_contract_gaps": [{"decision_id": 7, "reason": "gap"}],
                "blocked_reason_counts": {"gap": 1},
            }

    monkeypatch.setattr(system_audit, "ShadowMissedOpportunityClosedLoopService", FakeService)

    card = await system_audit._shadow_missed_opportunity_audit()

    assert card["status"] == "warning"
    assert card["details"]["read_only"] is True
    observation = card["details"]["return_observations"][0]
    assert observation["observation_only"] is True
    assert observation["can_authorize_entry"] is False
    assert observation["can_change_size_or_leverage"] is False


@pytest.mark.asyncio
async def test_position_capacity_audit_is_critical_for_economics_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeService:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def report(self) -> dict[str, Any]:
            return {
                "open_position_count": 2,
                "position_economics_complete_count": 1,
                "position_economics_incomplete_count": 1,
                "dynamic_exit_decision_count": 1,
                "executed_dynamic_exit_contract_gap_count": 0,
                "policy": {"strategy_learning_cannot_expand_capacity": True},
            }

    monkeypatch.setattr(system_audit, "PositionCapacityReleaseAuditService", FakeService)

    card = await system_audit._position_capacity_release_audit()

    assert card["status"] == "critical"
    assert card["details"]["read_only"] is True
    assert card["details"]["live_sizing_mutation"] is False


def test_phase3_audit_card_uses_dynamic_go_no_go_contract() -> None:
    card = system_audit._phase3_go_no_go_audit_from_cards(_required_go_no_go_cards())

    assert card["status"] == "ok"
    assert card["details"]["status"] == "go"
    assert card["details"]["ready"] is True
    assert card["evidence"][0] == {"label": "已就绪", "value": True}


@pytest.mark.asyncio
async def test_phase3_handoff_audit_is_permissionless_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeService:
        def report(self) -> dict[str, Any]:
            return {
                "status": "dynamic_return_ready",
                "ready": True,
                "audit_only": True,
                "read_only": True,
                "production_permission": False,
                "starts_trading_service": False,
                "submits_orders": False,
                "changes_model_routing": False,
                "blockers": [],
                "warnings": [{"code": "observation_report_missing"}],
            }

    monkeypatch.setattr(system_audit, "Phase3StageHandoffService", FakeService)

    card = await system_audit._phase3_stage_handoff_audit()

    assert card["status"] == "warning"
    assert card["details"]["production_permission"] is False
    assert card["details"]["observing"] is True
    assert card["evidence"][0] == {"label": "已就绪", "value": True}


@pytest.mark.asyncio
async def test_strategy_closed_loop_is_critical_for_execution_contract_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRootService:
        async def report(self) -> dict[str, Any]:
            return {"live_ml_blocked_count": 0}

    class FakeContractService:
        async def report(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "summary": {
                    "contract_violation_count": 1,
                    "realized_net_pnl_usdt": -1.0,
                }
            }

    monkeypatch.setattr(system_audit, "StrategySignalRootCauseAuditService", FakeRootService)
    monkeypatch.setattr(system_audit, "TradeExecutionContractService", FakeContractService)

    card = await system_audit._strategy_closed_loop_audit()

    assert card["status"] == "critical"
    assert card["details"]["audit_only"] is True
    assert "live_mutation" not in card["details"]


@pytest.mark.asyncio
async def test_trade_execution_contract_timeout_is_explicitly_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class TimeoutService:
        async def report(self, **_kwargs: Any) -> dict[str, Any]:
            raise TimeoutError("contract query exceeded deadline")

    monkeypatch.setattr(system_audit, "TradeExecutionContractService", TimeoutService)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_cache", None)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_report_task", None)

    card = await system_audit._trade_execution_contract_audit()

    assert card["status"] == "warning"
    assert card["details"]["report_available"] is False
    assert card["details"]["timeout"] is True
    assert card["details"]["summary"] == {}


@pytest.mark.asyncio
async def test_strategy_closed_loop_does_not_turn_contract_timeout_into_ok(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRootService:
        async def report(self) -> dict[str, Any]:
            return {"live_ml_blocked_count": 0}

    class TimeoutService:
        async def report(self, **_kwargs: Any) -> dict[str, Any]:
            raise TimeoutError("contract query exceeded deadline")

    monkeypatch.setattr(system_audit, "StrategySignalRootCauseAuditService", FakeRootService)
    monkeypatch.setattr(system_audit, "TradeExecutionContractService", TimeoutService)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_cache", None)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_report_task", None)

    card = await system_audit._strategy_closed_loop_audit()

    assert card["status"] == "warning"
    assert card["details"]["report_available"] is False
    assert card["details"]["timeout"] is True


@pytest.mark.asyncio
async def test_trade_execution_contract_report_is_shared_across_audit_cards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    class FakeRootService:
        async def report(self) -> dict[str, Any]:
            return {"live_ml_blocked_count": 0}

    class FakeContractService:
        async def report(self, **_kwargs: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return {
                "summary": {
                    "contract_violation_count": 0,
                    "entry_authoritative_fill_sync_pending_count": 0,
                    "realized_net_pnl_usdt": 0.0,
                }
            }

    monkeypatch.setattr(system_audit, "TradeExecutionContractService", FakeContractService)
    monkeypatch.setattr(system_audit, "StrategySignalRootCauseAuditService", FakeRootService)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_cache", None)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_report_task", None)

    contract_card = await system_audit._trade_execution_contract_audit()
    closed_loop_card = await system_audit._strategy_closed_loop_audit()

    assert contract_card["details"]["report_available"] is True
    assert closed_loop_card["status"] == "ok"
    assert calls == 1


@pytest.mark.asyncio
async def test_trade_execution_contract_report_creation_is_serialized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    calls = 0

    class FakeContractService:
        async def report(self, **_kwargs: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.01)
            return {
                "summary": {
                    "contract_violation_count": 0,
                    "entry_authoritative_fill_sync_pending_count": 0,
                }
            }

    monkeypatch.setattr(system_audit, "TradeExecutionContractService", FakeContractService)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_cache", None)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_report_task", None)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_report_lock", None)

    reports = await asyncio.gather(
        system_audit._load_trade_execution_contract_report(),
        system_audit._load_trade_execution_contract_report(),
    )

    assert calls == 1
    assert all(report["report_available"] is True for report in reports)


@pytest.mark.asyncio
async def test_trade_execution_contract_result_is_cached_when_waiter_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    calls = 0

    class SlowContractService:
        async def report(self, **_kwargs: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.03)
            return {"summary": {"contract_violation_count": 0}}

    monkeypatch.setattr(system_audit, "TradeExecutionContractService", SlowContractService)
    monkeypatch.setattr(system_audit, "TRADE_EXECUTION_CONTRACT_REPORT_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_cache", None)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_report_task", None)
    monkeypatch.setattr(system_audit, "_trade_execution_contract_report_lock", None)

    waiter = asyncio.create_task(system_audit._load_trade_execution_contract_report())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await asyncio.sleep(0.05)

    report = await system_audit._load_trade_execution_contract_report()

    assert calls == 1
    assert report["report_available"] is True
