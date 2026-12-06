import asyncio
import inspect
import json
import threading
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pandas as pd
import pytest

import services.model_training_coordinator as model_training_coordinator
import services.sync_service as sync_module
import services.trading_service as trading_service
from ai_brain.base_model import Action, DecisionOutput
from core.phase3_model_contract import PHASE3_TARGET_CALLER_TIMEOUT_SECONDS
from core.symbols import normalize_trading_symbol
from core.trading_mode import mode_manager
from executor.base_executor import ExecutionResult, OrderStatus
from risk_manager.engine import RiskEngine
from services.account_accounting_service import AccountAccountingService
from services.analysis_services import (
    MarketAnalysisService,
    PositionReviewService,
    round_cancellation_state,
)
from services.decision_final_state_ensurer import DecisionFinalStateEnsurer
from services.decision_persistence_service import DecisionPersistenceService
from services.decision_state import DecisionStage, DecisionStageStatus, append_decision_stage
from services.entry_fee_provider import EntryFeeProvider
from services.entry_market_data_quality import EntryMarketDataQualityPolicy, MarketValueReader
from services.entry_opportunity_score import EntryOpportunityScorePolicy
from services.entry_profit_risk_sizing import EntryProfitRiskSizingPolicy
from services.exchange_backed_position_provider import ExchangeBackedPositionProvider
from services.exchange_close_fill_finder import ExchangeCloseFillFinder
from services.exchange_position_state import (
    ExchangePositionStatePolicy,
    ExchangeProtectionMapProvider,
)
from services.execution_allocation_service import ExecutionAllocationService
from services.execution_service import ExecutionService
from services.expert_memory_service import ExpertMemoryService
from services.market_analysis_defer_tracker import MarketAnalysisDeferTracker
from services.memory_position_store import MemoryPositionStore
from services.ml_signal_service import MLSignalService
from services.normal_paper_trade import (
    NORMAL_PAPER_TRADE_VERSION,
    PAPER_TRAINING_REVIEW_GROUP_LIMIT,
    build_normal_paper_trade_contract,
)
from services.paper_bootstrap_canary import PAPER_BOOTSTRAP_POSITION_LIFECYCLE_VERSION
from services.paper_training import (
    PAPER_TRAINING_POSITION_LIFECYCLE_VERSION,
)
from services.position_margin import PositionMarginCalculator
from services.position_profit_peaks import PositionProfitPeakTracker
from services.position_protection_fallback import PositionProtectionFallbackPolicy
from services.position_review_grouping import PositionReviewGroupingPolicy
from services.position_snapshot_syncer import PositionSnapshotSyncer
from services.position_time import PositionTimeParser
from services.production_trade_gate import PRODUCTION_TRADE_GATE_VERSION
from services.profit_training_contract import PROFIT_TRAINING_TARGET
from services.shadow_backtest_service import ShadowBacktestService
from services.stale_entry_candidate_expirer import StaleEntryCandidateExpirer
from services.sync_service import OPEN_ORDER_SNAPSHOT_UNKNOWN_KIND, OkxSyncService
from services.trading_policies import EntryPolicy, ExitPolicy, PolicyGateResult
from services.trading_service import (
    TradingService,
    _AnalysisRuntimeState,
    _feature_fetch_batch_timeout_seconds,
    _feature_fetch_wave_count,
)
from services.training_data_quality import DATA_QUALITY_VERSION


def test_position_analysis_identity_separates_phases_and_fast_exit_sides() -> None:
    service = TradingService.__new__(TradingService)
    service.decision_persistence = DecisionPersistenceService(
        normalize_symbol=normalize_trading_symbol,
    )

    def identity(
        action: Action, *, is_paper: bool = True, timeframe: str = "5m",
        raw: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, str]]:
        decision = DecisionOutput(
            model_name="ensemble_trader",
            symbol="BTC/USDT:USDT",
            action=action,
            confidence=0.0,
            reasoning="position analysis",
            raw_response={"analysis_type": "position_review", **(raw or {})},
            feature_snapshot={"technical_indicator_timeframe": timeframe},
        )
        service._attach_analysis_idempotency(decision, is_paper=is_paper)
        return (
            decision.raw_response["analysis_idempotency_key"],
            decision.raw_response["analysis_idempotency"],
        )

    token = trading_service._analysis_round_id_context.set("position-round")
    try:
        fast = {"fast_risk_trigger": "profit_drawdown_dynamic_position_scan"}
        fast_long, details = identity(Action.CLOSE_LONG, raw=fast)
        fast_short, _ = identity(Action.CLOSE_SHORT, raw=fast)
        review, _ = identity(Action.CLOSE_LONG)
        observation, _ = identity(Action.HOLD, raw={"position_fast_scan": {"skipped_llm": True}})
        live, _ = identity(Action.CLOSE_LONG, is_paper=False, raw=fast)
        replay, _ = identity(Action.CLOSE_LONG, timeframe="15m", raw=fast)
        review_replay, _ = identity(Action.CLOSE_SHORT, timeframe="15m")
    finally:
        trading_service._analysis_round_id_context.reset(token)

    assert len({fast_long, fast_short, review, observation, live}) == 5
    assert replay == fast_long
    assert review_replay == review
    assert details["phase"] == "fast_risk_exit"
    assert details["side"] == "long"


def _current_funding_fields() -> dict[str, Any]:
    now = datetime.now(UTC)
    observed_at = now - timedelta(seconds=2)
    return {
        "funding_data_available": True,
        "funding_rate": 0.0001,
        "funding_interval_minutes": 480.0,
        "next_funding_time": (now + timedelta(hours=8)).isoformat(),
        "funding_rate_observed_at": observed_at.isoformat(),
        "funding_rate_received_at": (observed_at + timedelta(seconds=1)).isoformat(),
    }


@pytest.mark.parametrize(
    ("total_count", "concurrency", "expected"),
    [
        (11, 8, 2),
        (48, 8, 6),
        (8, 8, 1),
        (0, 8, 1),
        (11, 0, 11),
        (11, -1, 11),
    ],
)
def test_feature_fetch_wave_count_covers_every_concurrency_wave(
    total_count: int,
    concurrency: int,
    expected: int,
) -> None:
    assert _feature_fetch_wave_count(total_count, concurrency) == expected


def test_feature_fetch_batch_timeout_covers_partial_second_wave() -> None:
    assert _feature_fetch_batch_timeout_seconds(
        feature_timeout=8.0,
        total_count=11,
        concurrency=8,
    ) == 18.0


def _decision(action: Action) -> DecisionOutput:
    return DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=action,
        confidence=0.8,
        reasoning="测试决策",
        position_size_pct=0.05,
        suggested_leverage=3.0,
        raw_response={},
        feature_snapshot={"current_price": 100.0},
    )


@pytest.mark.asyncio
async def test_local_ml_signal_context_offloads_and_serializes_predictions() -> None:
    service = TradingService.__new__(TradingService)
    service._local_ml_inference_lock = asyncio.Lock()
    main_thread_id = threading.get_ident()
    worker_thread_ids: list[int] = []
    active_predictions = 0
    max_active_predictions = 0

    class Predictor:
        def predict(self, features: dict[str, str]) -> dict[str, str]:
            nonlocal active_predictions, max_active_predictions
            worker_thread_ids.append(threading.get_ident())
            active_predictions += 1
            max_active_predictions = max(max_active_predictions, active_predictions)
            time.sleep(0.02)
            active_predictions -= 1
            return features

        @staticmethod
        def strategy_blueprint() -> dict[str, object]:
            return {
                "version": "blueprint-v1",
                "model_version": "champion-v1",
                "paper_execution_eligible": True,
                "live_execution_permission": False,
                "eligible_sides": ["long"],
            }

    service.ml_signal_service = Predictor()

    first, second = await asyncio.gather(
        service._local_ml_signal_context({"symbol": "BTC/USDT"}),
        service._local_ml_signal_context({"symbol": "ETH/USDT"}),
    )

    assert first["symbol"] == "BTC/USDT"
    assert second["symbol"] == "ETH/USDT"
    assert first["strategy_blueprint"]["model_version"] == "champion-v1"
    assert second["strategy_blueprint"]["model_version"] == "champion-v1"
    assert max_active_predictions == 1
    assert worker_thread_ids
    assert all(thread_id != main_thread_id for thread_id in worker_thread_ids)


@pytest.mark.asyncio
async def test_local_ml_signal_failure_is_isolated_from_other_analysis_sources() -> None:
    service = TradingService.__new__(TradingService)
    service._local_ml_inference_lock = asyncio.Lock()

    class Predictor:
        def predict(self, _features: dict[str, str]) -> dict[str, str]:
            raise ValueError("artifact feature contract mismatch")

        @staticmethod
        def strategy_blueprint() -> dict[str, object]:
            return {
                "version": "blueprint-v1",
                "model_version": "champion-v1",
                "paper_execution_eligible": True,
                "live_execution_permission": False,
                "eligible_sides": ["long"],
            }

    service.ml_signal_service = Predictor()

    result = await service._local_ml_signal_context({"symbol": "BTC/USDT"})

    assert result["available"] is False
    assert result["status"] == "inference_unavailable"
    assert result["reason"] == "local_ml_inference_failed"
    assert result["production_permission"] is False
    assert "artifact feature contract mismatch" in result["error"]
    assert result["strategy_blueprint"]["model_version"] == "champion-v1"
    assert result["strategy_blueprint_binding"]["authority_available"] is True
    assert service._local_ml_inference_lock.locked() is False


@pytest.mark.asyncio
async def test_local_ml_signal_missing_blueprint_provider_fails_closed() -> None:
    service = TradingService.__new__(TradingService)
    service._local_ml_inference_lock = asyncio.Lock()
    service.ml_signal_service = SimpleNamespace(
        predict=lambda _features: {"available": True, "status": "ready"}
    )

    result = await service._local_ml_signal_context({"symbol": "BTC/USDT"})

    assert result["strategy_blueprint"]["authority_available"] is False
    assert result["strategy_blueprint"]["eligible_sides"] == []
    assert result["strategy_blueprint_binding"]["authority_available"] is False
    assert result["strategy_blueprint_binding"]["resolution_error"] == (
        "strategy_blueprint_provider_unavailable"
    )


@pytest.mark.asyncio
async def test_round_unresolved_decision_finalizer_fills_reason_and_terminal_state() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[tuple[str, Any]] = []

    class _DecisionPersistence:
        async def fill_missing_reasons(self, decision_ids, reason):
            calls.append(("fill", sorted(decision_ids), reason))

        async def finalize_unresolved_decisions(self, decisions, reason):
            calls.append(("finalize", sorted(decisions), reason))

    service.decision_persistence = _DecisionPersistence()
    decision = _decision(Action.LONG)

    await service._finalize_round_unresolved_decisions({7}, {7: decision}, "轮次被取消")

    assert calls == [("finalize", [7], "轮次被取消")]


@pytest.mark.asyncio
async def test_round_unresolved_finalizer_ignores_hold_decisions() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[tuple[str, Any]] = []

    class _DecisionPersistence:
        async def fill_missing_reasons(self, decision_ids, reason):
            calls.append(("fill", sorted(decision_ids), reason))

        async def finalize_unresolved_decisions(self, decisions, reason):
            calls.append(("finalize", sorted(decisions), reason))

    service.decision_persistence = _DecisionPersistence()

    await service._finalize_round_unresolved_decisions(
        {7, 8},
        {7: _decision(Action.HOLD), 8: _decision(Action.SHORT)},
        "round ended",
    )

    assert calls == [("finalize", [8], "round ended")]


@pytest.mark.asyncio
async def test_round_unresolved_finalizer_preserves_existing_terminal_entry_reason() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[tuple[str, Any]] = []

    class _DecisionPersistence:
        async def finalize_unresolved_decisions(self, decisions, reason):
            calls.append(("finalize", sorted(decisions), reason))

    service.decision_persistence = _DecisionPersistence()
    decision = _decision(Action.LONG)
    decision.raw_response = append_decision_stage(
        decision.raw_response,
        DecisionStage.STRATEGY_ARBITRATION,
        DecisionStageStatus.SKIPPED,
        "该币种正由另一条分析流程处理，本轮跳过重复开仓。",
        {"skip_kind": "analysis_symbol_claimed"},
    )

    await service._finalize_round_unresolved_decisions({7}, {7: decision}, "round ended")

    assert calls == []


def test_trading_service_detects_policy_skipped_execution_result() -> None:
    result = ExecutionResult(
        order_id="rejected",
        symbol="BTC/USDT",
        side="long",
        order_type="market",
        quantity=0.0,
        price=0.0,
        status=OrderStatus.REJECTED,
        raw_response={
            "execution_skipped": True,
            "skip_kind": "entry_evidence_shadow_only",
        },
    )

    assert TradingService._is_policy_skipped_execution_result(result) is True


def test_parallel_market_position_runtime_state_is_isolated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._start_time = datetime.now(UTC) - timedelta(minutes=5)
    service._current_stage = "idle"
    service._last_round_started_at = None
    service._last_round_finished_at = None
    service._last_round_error = None
    service._last_market_round_started_at = None
    service._last_market_round_finished_at = None
    service._last_position_round_started_at = None
    service._last_position_round_finished_at = None
    service._last_market_candidate_funnel = {
        "market_feature_after_dedupe_count": 0,
        "rank_underfill_reason": "missing_indicator_snapshot",
    }
    service._last_market_round_summary = {
        "status": "ok",
        "decision_count": 0,
        "execution_count": 0,
    }
    service._okx_authoritative_sync_task = None
    service._okx_authoritative_sync_started_at = None
    service._okx_authoritative_sync_last_success_at = None
    service._okx_authoritative_sync_last_failure_at = None
    service._okx_authoritative_sync_last_error = None
    service._okx_authoritative_sync_last_duration_seconds = None
    service._okx_authoritative_sync_last_result_count = None
    service._okx_authoritative_sync_last_result_kinds = {}
    service._okx_authoritative_sync_last_requires_attention_count = 0
    service._okx_authoritative_sync_last_samples = []
    service._okx_authoritative_sync_success_count = 0
    service._okx_authoritative_sync_failure_count = 0
    service._analysis_runtime = {
        "market": _AnalysisRuntimeState(),
        "position": _AnalysisRuntimeState(),
        "full": _AnalysisRuntimeState(),
    }

    from config.settings import settings

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(settings.__class__, "data_dir", property(lambda _self: data_dir))

    market_start = datetime.now(UTC) - timedelta(seconds=20)
    position_start = datetime.now(UTC) - timedelta(seconds=5)
    service._start_runtime_round("market", market_start)
    service._set_loop_stage("fetch_features", scope="market")
    service._start_runtime_round("position", position_start)
    service._set_loop_stage("review_open_positions", scope="position")
    service._finish_runtime_round("position", datetime.now(UTC), ok=True)
    service._write_runtime_heartbeat()

    payload = json.loads((data_dir / "trading_runtime_status.json").read_text(encoding="utf-8"))

    assert payload["market_round_active"] is True
    assert payload["market_current_stage"] == "fetch_features"
    assert payload["market_stage_durations"]
    assert payload["market_stage_durations"][-1]["stage"] == "starting"
    assert payload["position_round_active"] is False
    assert payload["position_current_stage"] == "idle"
    assert payload["position_stage_durations"]
    assert payload["round_active"] is True
    assert payload["current_stage"] == "fetch_features"
    assert payload["last_market_candidate_funnel"]["rank_underfill_reason"] == (
        "missing_indicator_snapshot"
    )
    assert payload["last_market_round_summary"]["decision_count"] == 0
    assert payload["okx_authoritative_sync"]["status"] == "pending"
    assert payload["okx_authoritative_sync"]["source"] == "okx_private_api_current_positions"
    assert payload["okx_authoritative_sync"]["last_result_kinds"] == {}
    assert payload["okx_authoritative_sync"]["last_requires_attention_count"] == 0
    assert payload["okx_authoritative_sync"]["last_samples"] == []
    assert TradingService._is_policy_skipped_execution_result(None) is False


@pytest.mark.asyncio
async def test_okx_balance_snapshot_returns_stale_cache_and_refreshes_in_background() -> None:
    service = TradingService.__new__(TradingService)
    service._okx_balance_snapshot_cache = {
        "paper": {
            "snapshot": {"free": 123.0, "equity": 456.0},
            "fetched_at": datetime.now(UTC)
            - timedelta(seconds=trading_service.OKX_BALANCE_SNAPSHOT_FRESH_SECONDS + 1),
        }
    }
    service._okx_balance_snapshot_locks = {}
    service._okx_balance_snapshot_refresh_tasks = {}
    refresh_calls: list[str] = []

    async def fake_refresh(mode: str) -> None:
        refresh_calls.append(mode)
        await asyncio.sleep(0)

    service._refresh_okx_balance_snapshot_for_mode = fake_refresh  # type: ignore[method-assign]

    snapshot = await service._get_okx_balance_snapshot_for_mode("paper")

    assert snapshot is not None
    assert snapshot["free"] == 123.0
    assert snapshot["stale"] is True
    assert snapshot["refresh_in_background"] is True
    task = service._okx_balance_snapshot_refresh_tasks["paper"]
    await task
    assert refresh_calls == ["paper"]


@pytest.mark.asyncio
async def test_okx_balance_snapshot_does_not_bypass_temporary_service_circuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._okx_balance_snapshot_cache = {}
    service._okx_balance_snapshot_locks = {}
    service._okx_balance_snapshot_refresh_tasks = {}

    class TemporaryUnavailableExecutor:
        async def get_balance_snapshot(self, _asset: str) -> dict[str, Any]:
            return {
                "error": (
                    "OKX API error [50001]: private service circuit open; "
                    "retry after 5.0s"
                )
            }

    service._okx_paper = TemporaryUnavailableExecutor()
    service._okx_live = None

    def unexpected_fallback(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("temporary service errors must not create a fallback executor")

    monkeypatch.setattr(trading_service, "OKXExecutor", unexpected_fallback)

    snapshot = await service._get_okx_balance_snapshot_for_mode("paper")

    assert snapshot is None


@pytest.mark.asyncio
async def test_stop_writes_inactive_runtime_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._start_time = datetime.now(UTC) - timedelta(minutes=5)
    service._current_stage = "idle"
    service._last_round_started_at = None
    service._last_round_finished_at = None
    service._last_round_error = None
    service._last_market_round_started_at = None
    service._last_market_round_finished_at = None
    service._last_position_round_started_at = None
    service._last_position_round_finished_at = None
    service._analysis_runtime = {
        "market": _AnalysisRuntimeState(),
        "position": _AnalysisRuntimeState(),
        "full": _AnalysisRuntimeState(),
    }
    service._position_analysis_task = None
    service._market_analysis_task = None
    service._runtime_heartbeat_task = None
    service._okx_authoritative_sync_task = None
    service._ml_auto_train_task = None
    service.paper_executor = None
    service._okx_paper = None
    service._okx_live = None
    service._okx_authoritative_sync_started_at = None
    service._okx_authoritative_sync_last_success_at = None
    service._okx_authoritative_sync_last_failure_at = None
    service._okx_authoritative_sync_last_error = None
    service._okx_authoritative_sync_last_duration_seconds = None
    service._okx_authoritative_sync_last_result_count = None
    service._okx_authoritative_sync_last_result_kinds = {}
    service._okx_authoritative_sync_last_requires_attention_count = 0
    service._okx_authoritative_sync_last_samples = []
    service._okx_authoritative_sync_success_count = 0
    service._okx_authoritative_sync_failure_count = 0

    class FakeModelRegistry:
        async def shutdown_all(self) -> None:
            return None

    service.models = FakeModelRegistry()
    from config.settings import settings

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(settings.__class__, "data_dir", property(lambda _self: data_dir))

    await service.stop()

    payload = json.loads((data_dir / "trading_runtime_status.json").read_text(encoding="utf-8"))
    assert payload["running"] is False
    assert payload["round_active"] is False
    assert payload["current_stage"] == "idle"
    assert payload["okx_authoritative_sync"]["status"] == "pending"


@pytest.mark.asyncio
async def test_okx_authoritative_sync_loop_reconciles_current_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    calls: list[dict[str, Any]] = []

    class FakeOkxSyncService:
        async def reconcile_positions(
            self,
            reason,
            timeout_seconds,
            lock_wait_seconds,
            record_timeout_error,
        ):
            calls.append(
                {
                    "reason": reason,
                    "timeout_seconds": timeout_seconds,
                    "lock_wait_seconds": lock_wait_seconds,
                    "record_timeout_error": record_timeout_error,
                }
            )
            return [
                {
                    "kind": "snapshot_update",
                    "symbol": "BTC/USDT",
                    "side": "long",
                    "exchange_order_id": None,
                    "note": "updated from OKX",
                },
                {
                    "kind": "missing_exchange_position_without_close_fill",
                    "symbol": "SPK/USDT",
                    "side": "short",
                    "exchange_order_id": None,
                    "requires_attention": True,
                    "note": "waiting for authoritative close fill",
                },
            ]

    async def fake_sleep(_seconds: float) -> None:
        service._running = False

    monkeypatch.setattr(trading_service.asyncio, "sleep", fake_sleep)
    service.okx_sync_service = FakeOkxSyncService()
    service.okx_authoritative_sync_interval_seconds = lambda: 20.0  # type: ignore[method-assign]
    service.okx_authoritative_sync_timeout_seconds = lambda: 8.0  # type: ignore[method-assign]
    service._okx_authoritative_sync_task = None
    service._okx_authoritative_sync_started_at = None
    service._okx_authoritative_sync_last_success_at = None
    service._okx_authoritative_sync_last_failure_at = None
    service._okx_authoritative_sync_last_error = None
    service._okx_authoritative_sync_last_duration_seconds = None
    service._okx_authoritative_sync_last_result_count = None
    service._okx_authoritative_sync_last_result_kinds = {}
    service._okx_authoritative_sync_last_requires_attention_count = 0
    service._okx_authoritative_sync_last_samples = []
    service._okx_authoritative_sync_success_count = 0
    service._okx_authoritative_sync_failure_count = 0

    await service._okx_authoritative_sync_loop()

    assert calls == [
        {
            "reason": "auto okx authoritative sync",
            "timeout_seconds": 8.0,
            "lock_wait_seconds": 0.1,
            "record_timeout_error": False,
        }
    ]
    status = service._okx_authoritative_sync_status_payload()
    assert status["status"] == "ok"
    assert status["success_count"] == 1
    assert status["failure_count"] == 0
    assert status["last_success_at"]
    assert status["last_error"] is None
    assert status["last_result_count"] == 2
    assert status["last_result_kinds"] == {
        "snapshot_update": 1,
        "missing_exchange_position_without_close_fill": 1,
    }
    assert status["last_requires_attention_count"] == 1
    assert status["last_samples"][1]["symbol"] == "SPK/USDT"
    assert status["last_samples"][1]["requires_attention"] is True


@pytest.mark.asyncio
async def test_okx_settlement_fact_sync_loop_counts_deferred_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._okx_settlement_fact_sync_last_started_at = None
    service._okx_settlement_fact_sync_last_finished_at = None
    service._okx_settlement_fact_sync_last_row = None
    service._okx_settlement_fact_sync_last_error = None
    service._okx_settlement_fact_sync_success_count = 0
    service._okx_settlement_fact_sync_deferred_count = 0
    service._okx_settlement_fact_sync_failure_count = 0
    service.okx_settlement_fact_sync_interval_seconds = lambda: 60.0  # type: ignore[method-assign]

    class FakeSettlementFactSync:
        async def sync_once(self) -> dict[str, Any]:
            return {
                "status": "deferred",
                "position_history_inserted_count": 0,
                "position_history_updated_count": 0,
                "deferred_stages": ["account_bills"],
            }

    service.okx_settlement_fact_sync_factory = (
        lambda **_kwargs: FakeSettlementFactSync()
    )

    async def fake_sleep(_seconds: float) -> None:
        service._running = False

    monkeypatch.setattr(trading_service.asyncio, "sleep", fake_sleep)

    await service._okx_settlement_fact_sync_loop()

    status = service._okx_settlement_fact_sync_status_payload()
    assert status["status"] == "deferred"
    assert status["success_count"] == 0
    assert status["deferred_count"] == 1
    assert status["failure_count"] == 0


@pytest.mark.asyncio
async def test_okx_lifecycle_fragment_repair_runs_immediately_then_waits_five_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._okx_lifecycle_fragment_repair_task = None
    service._okx_lifecycle_fragment_repair_last_started_at = None
    service._okx_lifecycle_fragment_repair_last_finished_at = None
    service._okx_lifecycle_fragment_repair_last_row = None
    service._okx_lifecycle_fragment_repair_last_error = None
    service._okx_lifecycle_fragment_repair_success_count = 0
    service._okx_lifecycle_fragment_repair_failure_count = 0
    service.okx_lifecycle_fragment_repair_interval_seconds = (
        lambda: 300.0
    )  # type: ignore[method-assign]
    calls: list[dict[str, Any]] = []
    sleeps: list[float] = []

    class FakeRepairService:
        async def repair_missing_lifecycle_fragments_once(self) -> dict[str, Any]:
            return {"created_count": 2, "samples": []}

    def factory(**kwargs: Any) -> FakeRepairService:
        calls.append(kwargs)
        return FakeRepairService()

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        service._running = False

    service.okx_position_settlement_sync_factory = factory
    monkeypatch.setattr(trading_service.asyncio, "sleep", fake_sleep)

    await service._okx_lifecycle_fragment_repair_loop()

    status = service._okx_lifecycle_fragment_repair_status_payload()
    assert calls == [{"mode": mode_manager.mode.value}]
    assert sleeps == [300.0]
    assert status["status"] == "ok"
    assert status["success_count"] == 1
    assert status["failure_count"] == 0
    assert status["last_row"]["created_count"] == 2


@pytest.mark.asyncio
async def test_okx_position_settlement_loop_skips_lifecycle_fragment_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._okx_position_settlement_sync_task = None
    service._okx_position_settlement_sync_last_started_at = None
    service._okx_position_settlement_sync_last_finished_at = None
    service._okx_position_settlement_sync_last_row = None
    service._okx_position_settlement_sync_last_error = None
    service._okx_position_settlement_sync_success_count = 0
    service._okx_position_settlement_sync_failure_count = 0
    service.okx_position_settlement_sync_interval_seconds = (
        lambda: 10.0
    )  # type: ignore[method-assign]
    repair_flags: list[bool] = []

    class FakeSettlementService:
        async def sync_once(
            self,
            *,
            include_lifecycle_fragment_repair: bool,
        ) -> dict[str, Any]:
            repair_flags.append(include_lifecycle_fragment_repair)
            return {"status": "ok", "checked_count": 0}

    service.okx_position_settlement_sync_factory = lambda **_kwargs: (
        FakeSettlementService()
    )

    async def fake_sleep(_seconds: float) -> None:
        service._running = False

    monkeypatch.setattr(trading_service.asyncio, "sleep", fake_sleep)

    await service._okx_position_settlement_sync_loop()

    assert repair_flags == [False]


@pytest.mark.asyncio
async def test_okx_settlement_fact_sync_schedules_feedback_without_blocking_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._okx_settlement_fact_sync_last_started_at = None
    service._okx_settlement_fact_sync_last_finished_at = None
    service._okx_settlement_fact_sync_last_row = None
    service._okx_settlement_fact_sync_last_error = None
    service._okx_settlement_fact_sync_success_count = 0
    service._okx_settlement_fact_sync_deferred_count = 0
    service._okx_settlement_fact_sync_failure_count = 0
    service._authoritative_outcome_feedback_task = None
    service._authoritative_outcome_feedback_last_started_at = None
    service._authoritative_outcome_feedback_last_finished_at = None
    service._authoritative_outcome_feedback_last_result = None
    service._authoritative_outcome_feedback_last_error = None
    service._authoritative_outcome_feedback_scheduled_count = 0
    service._authoritative_outcome_feedback_coalesced_count = 0
    service.okx_settlement_fact_sync_interval_seconds = lambda: 60.0  # type: ignore[method-assign]
    feedback_started = asyncio.Event()
    feedback_release = asyncio.Event()

    class FakeSettlementFactSync:
        async def sync_once(self) -> dict[str, Any]:
            return {
                "status": "ok",
                "position_history_inserted_count": 1,
                "position_history_updated_count": 0,
            }

    class FakeExpertMemoryService:
        async def backfill_trade_reflections(self, _mode: str) -> dict[str, Any]:
            feedback_started.set()
            await feedback_release.wait()
            return {"status": "completed", "processed": 1}

    service.okx_settlement_fact_sync_factory = lambda **_kwargs: FakeSettlementFactSync()
    service.expert_memory_service = FakeExpertMemoryService()

    async def fake_sleep(_seconds: float) -> None:
        service._running = False

    monkeypatch.setattr(trading_service.asyncio, "sleep", fake_sleep)

    await service._okx_settlement_fact_sync_loop()

    row = service._okx_settlement_fact_sync_last_row
    assert row is not None
    assert row["authoritative_outcome_feedback"]["status"] == "scheduled"
    assert service._authoritative_outcome_feedback_scheduled_count == 1
    await asyncio.wait_for(feedback_started.wait(), timeout=0.2)
    feedback_release.set()
    task = service._authoritative_outcome_feedback_task
    assert task is not None
    await asyncio.wait_for(task, timeout=0.2)
    assert service._authoritative_outcome_feedback_last_result == {
        "status": "completed",
        "processed": 1,
    }


@pytest.mark.asyncio
async def test_authoritative_feedback_retries_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._authoritative_outcome_feedback_task = None
    service._authoritative_outcome_feedback_last_started_at = None
    service._authoritative_outcome_feedback_last_finished_at = None
    service._authoritative_outcome_feedback_last_result = None
    service._authoritative_outcome_feedback_last_error = None
    service._authoritative_outcome_feedback_scheduled_count = 0
    service._authoritative_outcome_feedback_coalesced_count = 0
    calls = 0

    class FakeExpertMemoryService:
        async def backfill_trade_reflections(self, _mode: str) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if calls == 1:
                await asyncio.sleep(0.02)
            return {"status": "completed", "processed": 2}

    service.expert_memory_service = FakeExpertMemoryService()
    monkeypatch.setattr(
        trading_service,
        "AUTHORITATIVE_OUTCOME_FEEDBACK_TIMEOUT_SECONDS",
        0.001,
    )
    monkeypatch.setattr(
        trading_service,
        "AUTHORITATIVE_OUTCOME_FEEDBACK_RETRY_DELAY_SECONDS",
        0,
    )

    row = service._schedule_authoritative_outcome_feedback("paper", changed_count=0)
    assert row["status"] == "scheduled"
    task = service._authoritative_outcome_feedback_task
    assert task is not None
    await asyncio.wait_for(task, timeout=0.5)

    assert calls == 2
    assert service._authoritative_outcome_feedback_last_result == {
        "status": "completed",
        "processed": 2,
    }
    assert service._authoritative_outcome_feedback_last_error is None


@pytest.mark.asyncio
async def test_okx_authoritative_sync_loop_does_not_wait_for_order_fact_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    calls: list[dict[str, Any]] = []
    order_fact_started: list[bool] = []
    never_finish = asyncio.Event()

    class FakeOkxSyncService:
        async def reconcile_positions(
            self,
            reason,
            timeout_seconds,
            lock_wait_seconds,
            record_timeout_error,
        ):
            calls.append(
                {
                    "reason": reason,
                    "timeout_seconds": timeout_seconds,
                    "lock_wait_seconds": lock_wait_seconds,
                    "record_timeout_error": record_timeout_error,
                }
            )
            return [
                {
                    "kind": "snapshot_update",
                    "symbol": "BTC/USDT",
                    "side": "long",
                    "note": "updated from OKX",
                }
            ]

    class SlowOrderFactSyncService:
        async def sync(self) -> dict[str, Any]:
            order_fact_started.append(True)
            await never_finish.wait()
            return {"status": "ok", "okx_pull_available": True, "unverified_count": 0}

    def factory(**_kwargs: Any) -> SlowOrderFactSyncService:
        return SlowOrderFactSyncService()

    async def fake_sleep(_seconds: float) -> None:
        service._running = False

    monkeypatch.setattr(trading_service.asyncio, "sleep", fake_sleep)
    service.okx_sync_service = FakeOkxSyncService()
    service.okx_order_fact_sync_factory = factory
    service.okx_authoritative_sync_interval_seconds = lambda: 20.0  # type: ignore[method-assign]
    service.okx_authoritative_sync_timeout_seconds = lambda: 8.0  # type: ignore[method-assign]
    service._okx_authoritative_sync_task = None
    service._okx_authoritative_sync_started_at = None
    service._okx_authoritative_sync_last_success_at = None
    service._okx_authoritative_sync_last_failure_at = None
    service._okx_authoritative_sync_last_error = None
    service._okx_authoritative_sync_last_duration_seconds = None
    service._okx_authoritative_sync_last_result_count = None
    service._okx_authoritative_sync_last_result_kinds = {}
    service._okx_authoritative_sync_last_requires_attention_count = 0
    service._okx_authoritative_sync_last_degraded_count = 0
    service._okx_authoritative_sync_last_samples = []
    service._okx_authoritative_sync_success_count = 0
    service._okx_authoritative_sync_failure_count = 0
    service._okx_order_fact_sync_task = None
    service._okx_order_fact_sync_last_started_at = None
    service._okx_order_fact_sync_last_finished_at = None
    service._okx_order_fact_sync_last_row = None
    service._okx_order_fact_sync_last_error = None
    service._okx_order_fact_sync_success_count = 0
    service._okx_order_fact_sync_failure_count = 0

    await service._okx_authoritative_sync_loop()

    status = service._okx_authoritative_sync_status_payload()
    assert calls == [
        {
            "reason": "auto okx authoritative sync",
            "timeout_seconds": 8.0,
            "lock_wait_seconds": 0.1,
            "record_timeout_error": False,
        }
    ]
    assert status["status"] == "ok"
    assert status["last_result_kinds"] == {"snapshot_update": 1}
    assert status["last_requires_attention_count"] == 0
    assert status["last_duration_seconds"] is not None
    assert status["last_duration_seconds"] < 1.0
    assert status["order_fact_sync"]["task_running"] is True

    task = service._okx_order_fact_sync_task
    assert task is not None
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


@pytest.mark.asyncio
async def test_okx_order_fact_sync_background_backs_off_after_degraded_result() -> None:
    service = TradingService.__new__(TradingService)
    service.okx_order_fact_sync_factory = object()
    service._okx_order_fact_sync_task = None
    service._okx_order_fact_sync_last_finished_at = datetime.now(UTC) - timedelta(seconds=30)
    service._okx_order_fact_sync_last_row = {
        "kind": "order_fact_sync",
        "status": "warning",
        "okx_pull_available": False,
        "degraded": True,
    }
    service.okx_order_fact_sync_interval_seconds = lambda: 90.0  # type: ignore[method-assign]
    service.okx_order_fact_sync_degraded_interval_seconds = lambda: 240.0  # type: ignore[method-assign]

    service._start_okx_order_fact_sync_background()

    assert service._okx_order_fact_sync_task is None


@pytest.mark.asyncio
async def test_okx_background_fact_syncs_do_not_share_a_process_lock() -> None:
    assert not hasattr(TradingService, "_run_serialized_okx_fact_sync")
    assert not hasattr(TradingService, "_okx_fact_sync_serialization_lock")


@pytest.mark.asyncio
async def test_forced_order_fact_sync_queues_follow_up_while_task_is_running() -> None:
    service = TradingService.__new__(TradingService)
    service.okx_order_fact_sync_factory = object()
    service._okx_order_fact_sync_task = None
    service._okx_order_fact_sync_last_finished_at = None
    service._okx_order_fact_sync_force_pending = False
    starts = [asyncio.Event(), asyncio.Event()]
    releases = [asyncio.Event(), asyncio.Event()]
    calls = 0

    async def fake_sync() -> dict[str, Any]:
        nonlocal calls
        index = calls
        calls += 1
        starts[index].set()
        await releases[index].wait()
        return {"status": "ok", "okx_pull_available": True}

    service._sync_okx_order_facts_for_loop = fake_sync  # type: ignore[method-assign]

    service._start_okx_order_fact_sync_background(force=True)
    await asyncio.wait_for(starts[0].wait(), timeout=1.0)
    first_task = service._okx_order_fact_sync_task
    service.request_okx_order_fact_recovery("paper")

    assert service._okx_order_fact_sync_force_pending is True
    assert service._okx_order_fact_sync_task is first_task

    releases[0].set()
    await asyncio.wait_for(first_task, timeout=1.0)
    await asyncio.sleep(0)
    await asyncio.wait_for(starts[1].wait(), timeout=1.0)
    second_task = service._okx_order_fact_sync_task
    assert second_task is not None and second_task is not first_task

    releases[1].set()
    await asyncio.wait_for(second_task, timeout=1.0)
    await asyncio.sleep(0)

    assert calls == 2
    assert service._okx_order_fact_sync_force_pending is False


@pytest.mark.asyncio
async def test_okx_order_fact_sync_deferred_stages_do_not_block_runtime_gate() -> None:
    service = TradingService.__new__(TradingService)
    service.round_start_reconcile_timeout_seconds = lambda: 8.0  # type: ignore[method-assign]
    runner_kwargs: dict[str, Any] = {}

    async def isolated_runner(**kwargs: Any) -> dict[str, Any]:
        runner_kwargs.update(kwargs)
        return {
            "status": "deferred",
            "okx_pull_available": True,
            "confirmed_count": 96,
            "unverified_count": 0,
            "backfilled_count": 0,
            "deferred_stages": ["contract_sizes"],
            "process_isolated": True,
        }

    def direct_factory(**_kwargs: Any) -> Any:
        raise AssertionError("account discovery must not run in the trading process")

    service.okx_order_fact_sync_factory = direct_factory
    service._okx_order_fact_sync_isolated_runner = isolated_runner

    row = await service._sync_okx_order_facts_for_loop()

    assert row["kind"] == "order_fact_sync"
    assert row["requires_attention"] is False
    assert "deferred_stages=1" in row["note"]
    assert row["order_fact_sync"]["unverified_count"] == 0
    assert runner_kwargs["limit"] == 100
    assert runner_kwargs["timeout_seconds"] == 120.0
    assert row["order_fact_sync"]["process_isolated"] is True
    assert row["sync_scope"] == "account_discovery"
    assert service._okx_order_fact_discovery_last_finished_at is not None
    service._okx_order_fact_sync_last_row = row
    assert service._okx_order_fact_sync_status_payload()["sync_scope"] == "account_discovery"


@pytest.mark.asyncio
async def test_okx_order_fact_sync_uses_priority_scope_after_recent_account_discovery() -> None:
    service = TradingService.__new__(TradingService)
    factory_kwargs: dict[str, Any] = {}

    class FakeOrderFactSyncService:
        async def sync(self) -> dict[str, Any]:
            return {
                "status": "ok",
                "okx_pull_available": True,
                "confirmed_count": 0,
                "unverified_count": 0,
                "backfilled_count": 0,
                "deferred_stages": [],
            }

    def factory(**kwargs: Any) -> FakeOrderFactSyncService:
        factory_kwargs.update(kwargs)
        return FakeOrderFactSyncService()

    service.okx_order_fact_sync_factory = factory
    service._okx_order_fact_discovery_last_finished_at = datetime.now(UTC)

    row = await service._sync_okx_order_facts_for_loop()

    assert factory_kwargs["priority_only"] is True
    assert factory_kwargs["timeout_seconds"] == 60.0
    assert row["sync_scope"] == "priority"
    service._okx_order_fact_sync_last_row = row
    assert service._okx_order_fact_sync_status_payload()["sync_scope"] == "priority"


@pytest.mark.asyncio
async def test_okx_order_fact_sync_pull_degraded_does_not_create_state_difference() -> None:
    service = TradingService.__new__(TradingService)
    service.round_start_reconcile_timeout_seconds = lambda: 8.0  # type: ignore[method-assign]

    class FakeOrderFactSyncService:
        async def sync(self) -> dict[str, Any]:
            return {
                "status": "warning",
                "okx_pull_available": False,
                "local_checked": 231,
                "confirmed_count": 0,
                "unverified_count": 0,
                "backfilled_count": 0,
                "error": "TimeoutError",
            }

    def factory(**_kwargs: Any) -> FakeOrderFactSyncService:
        return FakeOrderFactSyncService()

    service.okx_order_fact_sync_factory = factory

    row = await service._sync_okx_order_facts_for_loop()
    summary = TradingService._okx_authoritative_sync_result_summary([row])

    assert row["kind"] == "order_fact_sync"
    assert row["requires_attention"] is False
    assert row["degraded"] is True
    assert row["okx_pull_available"] is False
    assert row["error"] == "TimeoutError"
    assert "OKX 订单事实同步降级" in row["note"]
    assert "不把拉取失败误判为当前状态差异" in row["note"]
    assert summary["requires_attention_count"] == 0
    assert summary["degraded_count"] == 1


@pytest.mark.asyncio
async def test_failed_account_discovery_backs_off_before_retrying_full_scan() -> None:
    service = TradingService.__new__(TradingService)

    class FakeOrderFactSyncService:
        async def sync(self) -> dict[str, Any]:
            return {
                "status": "deferred",
                "okx_pull_available": False,
                "confirmed_count": 0,
                "unverified_count": 0,
                "backfilled_count": 0,
                "error": "order_fact_sync_hard_deadline_exceeded",
            }

    service.okx_order_fact_sync_factory = lambda **_kwargs: FakeOrderFactSyncService()

    row = await service._sync_okx_order_facts_for_loop()

    assert row["sync_scope"] == "account_discovery"
    assert service._okx_order_fact_discovery_last_attempt_at is not None
    assert service._okx_order_fact_account_discovery_due() is False


@pytest.mark.asyncio
async def test_okx_order_fact_sync_unverified_still_blocks_runtime_gate() -> None:
    service = TradingService.__new__(TradingService)
    service.round_start_reconcile_timeout_seconds = lambda: 8.0  # type: ignore[method-assign]

    class FakeOrderFactSyncService:
        async def sync(self) -> dict[str, Any]:
            return {
                "status": "warning",
                "okx_pull_available": True,
                "local_checked": 3,
                "confirmed_count": 2,
                "unverified_count": 1,
                "backfilled_count": 0,
            }

    def factory(**_kwargs: Any) -> FakeOrderFactSyncService:
        return FakeOrderFactSyncService()

    service.okx_order_fact_sync_factory = factory

    row = await service._sync_okx_order_facts_for_loop()
    summary = TradingService._okx_authoritative_sync_result_summary([row])

    assert row["requires_attention"] is True
    assert row["degraded"] is False
    assert "未被 OKX 原生成交确认" in row["note"]
    assert summary["requires_attention_count"] == 1
    assert summary["degraded_count"] == 0


@pytest.mark.asyncio
async def test_okx_authoritative_sync_loop_records_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True

    class FakeOkxSyncService:
        async def reconcile_positions(
            self,
            reason,
            timeout_seconds,
            lock_wait_seconds,
            record_timeout_error,
        ):
            assert record_timeout_error is False
            raise RuntimeError("OKX timeout")

    async def fake_sleep(_seconds: float) -> None:
        service._running = False

    monkeypatch.setattr(trading_service.asyncio, "sleep", fake_sleep)
    service.okx_sync_service = FakeOkxSyncService()
    service.okx_authoritative_sync_interval_seconds = lambda: 20.0  # type: ignore[method-assign]
    service.okx_authoritative_sync_timeout_seconds = lambda: 8.0  # type: ignore[method-assign]
    service._okx_authoritative_sync_task = None
    service._okx_authoritative_sync_started_at = None
    service._okx_authoritative_sync_last_success_at = None
    service._okx_authoritative_sync_last_failure_at = None
    service._okx_authoritative_sync_last_error = None
    service._okx_authoritative_sync_last_duration_seconds = None
    service._okx_authoritative_sync_last_result_count = None
    service._okx_authoritative_sync_last_result_kinds = {}
    service._okx_authoritative_sync_last_requires_attention_count = 0
    service._okx_authoritative_sync_last_samples = []
    service._okx_authoritative_sync_success_count = 0
    service._okx_authoritative_sync_failure_count = 0

    await service._okx_authoritative_sync_loop()

    status = service._okx_authoritative_sync_status_payload()
    assert status["status"] == "warning"
    assert status["success_count"] == 0
    assert status["failure_count"] == 1
    assert status["last_failure_at"]
    assert "OKX timeout" in status["last_error"]


def test_okx_authoritative_sync_recent_success_downgrades_later_timeout() -> None:
    service = TradingService.__new__(TradingService)
    now = datetime(2026, 7, 3, 12, 0, tzinfo=UTC)
    service.okx_authoritative_sync_interval_seconds = lambda: 20.0  # type: ignore[method-assign]
    service._okx_authoritative_sync_started_at = now - timedelta(seconds=6)
    service._okx_authoritative_sync_last_success_at = now - timedelta(seconds=40)
    service._okx_authoritative_sync_last_failure_at = now - timedelta(seconds=5)
    service._okx_authoritative_sync_last_error = "TimeoutError"
    service._okx_authoritative_sync_last_duration_seconds = 10.0
    service._okx_authoritative_sync_last_result_count = 1
    service._okx_authoritative_sync_last_result_kinds = {"snapshot_update": 1}
    service._okx_authoritative_sync_last_requires_attention_count = 0
    service._okx_authoritative_sync_last_degraded_count = 0
    service._okx_authoritative_sync_last_samples = []
    service._okx_authoritative_sync_success_count = 3
    service._okx_authoritative_sync_failure_count = 1
    service._okx_authoritative_sync_task = None
    service._okx_order_fact_sync_status_payload = lambda _now=None: {"status": "ok"}

    status = service._okx_authoritative_sync_status_payload(now)

    assert status["status"] == "degraded"
    assert status["fresh_success_available"] is True
    assert status["last_failure_covered_by_fresh_success"] is True
    assert service._okx_authoritative_sync_entry_block_reason(now) is None


def test_successful_runtime_round_clears_recovered_scope_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._start_time = datetime.now(UTC) - timedelta(minutes=5)
    service._current_stage = "idle"
    service._last_round_started_at = None
    service._last_round_finished_at = None
    service._last_round_error = None
    service._last_market_round_started_at = None
    service._last_market_round_finished_at = None
    service._last_position_round_started_at = None
    service._last_position_round_finished_at = None
    service._analysis_runtime = {
        "market": _AnalysisRuntimeState(),
        "position": _AnalysisRuntimeState(),
        "full": _AnalysisRuntimeState(),
    }

    from config.settings import settings

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(settings.__class__, "data_dir", property(lambda _self: data_dir))

    market_start = datetime.now(UTC) - timedelta(seconds=20)
    service._start_runtime_round("market", market_start)
    scope_token = trading_service._analysis_scope_context.set("market")
    try:
        service.record_round_error(
            "exchange position reconciliation timed out during market round start; "
            "continuing with local position state"
        )
    finally:
        trading_service._analysis_scope_context.reset(scope_token)

    payload = json.loads((data_dir / "trading_runtime_status.json").read_text(encoding="utf-8"))
    assert payload["market_last_error"]
    assert payload["last_round_error"]
    assert service._last_round_error is None

    service._finish_runtime_round("market", datetime.now(UTC), ok=True)
    service._write_runtime_heartbeat()

    payload = json.loads((data_dir / "trading_runtime_status.json").read_text(encoding="utf-8"))
    assert payload["market_round_active"] is False
    assert payload["market_current_stage"] == "idle"
    assert payload["market_last_error"] is None
    assert payload["last_round_error"] is None


def test_round_start_reconciliation_uses_background_authority_when_fresh() -> None:
    service = TradingService.__new__(TradingService)
    service._okx_authoritative_sync_context_is_usable_for_market_scan = lambda: True  # type: ignore[method-assign]

    assert service._should_run_full_reconciliation_at_round_start("market") is False
    assert service._should_run_full_reconciliation_at_round_start("position") is False
    assert service._should_run_full_reconciliation_at_round_start("full") is True

    service._okx_authoritative_sync_context_is_usable_for_market_scan = lambda: False  # type: ignore[method-assign]
    assert service._should_run_full_reconciliation_at_round_start("position") is True


def test_market_scope_skips_sync_position_price_refresh_before_ai() -> None:
    assert TradingService._should_refresh_position_prices_before_review("market") is False
    assert TradingService._should_refresh_position_prices_before_review("position") is True
    assert TradingService._should_refresh_position_prices_before_review("full") is True


def test_market_scope_skips_pending_exit_recovery_before_ai() -> None:
    assert TradingService._should_recover_pending_exits_for_scope("market") is False
    assert TradingService._should_recover_pending_exits_for_scope("position") is True
    assert TradingService._should_recover_pending_exits_for_scope("full") is True


def test_market_auto_feature_fetch_can_build_cached_indicator_snapshots() -> None:
    options = TradingService._market_feature_fetch_options(
        run_market_analysis=True,
        run_position_analysis=False,
    )

    assert options == {
        "block_on_remote_ticker": False,
        "block_on_remote_indicators": False,
        "block_on_remote_derivatives": False,
        "allow_cached_indicator_build": True,
        "allow_indicator_background_refresh": False,
        "allow_derivatives_background_refresh": True,
        "require_funding": False,
    }


def test_position_discovery_refreshes_derivatives_without_blocking_round() -> None:
    options = TradingService._market_feature_fetch_options(
        run_market_analysis=False,
        run_position_analysis=True,
    )

    assert options["block_on_remote_ticker"] is False
    assert options["block_on_remote_indicators"] is False
    assert options["block_on_remote_derivatives"] is False
    assert options["allow_cached_indicator_build"] is True
    assert options["allow_indicator_background_refresh"] is True
    assert options["allow_derivatives_background_refresh"] is True
    assert options["require_funding"] is True


@pytest.mark.asyncio
async def test_final_market_candidate_refresh_prefers_fresh_complete_local_sources() -> None:
    service = TradingService.__new__(TradingService)
    received: dict[str, Any] = {}
    vector = SimpleNamespace(
        current_price=100.0,
        close=100.0,
        bid=99.9,
        ask=100.1,
        **_current_funding_fields(),
    )

    async def feature_snapshot(symbol: str, **kwargs: Any) -> Any:
        received["symbol"] = symbol
        received.update(kwargs)
        return vector

    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]

    result = await service._fresh_feature_vector_for_analysis("BTC/USDT")

    assert result is vector
    assert received == {
        "symbol": "BTC/USDT",
        "wait_for_sentiment": False,
        "block_on_remote_ticker": False,
        "block_on_remote_indicators": False,
        "block_on_remote_derivatives": False,
        "allow_cached_indicator_build": True,
        "allow_indicator_background_refresh": False,
        "allow_derivatives_background_refresh": False,
        "require_funding": False,
        "prioritize_indicator_build": True,
    }


@pytest.mark.asyncio
async def test_final_market_candidate_refresh_keeps_price_observation_without_funding_evidence() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[dict[str, Any]] = []
    incomplete = SimpleNamespace(current_price=100.0, close=100.0, bid=99.9, ask=100.1)

    async def feature_snapshot(_symbol: str, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return incomplete

    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]

    result = await service._fresh_feature_vector_for_analysis("BTC/USDT")

    assert result is incomplete
    assert result.market_data_observation_only is True
    assert result.market_data_observation_reasons == ["funding_evidence_unavailable"]
    assert len(calls) == 2
    assert calls[0]["require_funding"] is False
    assert calls[1]["require_funding"] is True


@pytest.mark.asyncio
async def test_final_market_candidate_refreshes_funding_when_receipt_clock_is_missing() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[dict[str, Any]] = []
    local_funding = _current_funding_fields()
    local_funding.pop("funding_rate_received_at")
    local = SimpleNamespace(
        current_price=100.0,
        close=100.0,
        bid=99.9,
        ask=100.1,
        **local_funding,
    )
    fresh = SimpleNamespace(
        current_price=100.0,
        close=100.0,
        bid=99.9,
        ask=100.1,
        **_current_funding_fields(),
    )

    async def feature_snapshot(_symbol: str, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return local if len(calls) == 1 else fresh

    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]

    result = await service._fresh_feature_vector_for_analysis("BTC/USDT")

    assert result is fresh
    assert len(calls) == 2
    assert calls[0]["block_on_remote_derivatives"] is False
    assert calls[0]["require_funding"] is False
    assert calls[1]["block_on_remote_derivatives"] is True
    assert calls[1]["require_funding"] is True


@pytest.mark.asyncio
async def test_final_market_candidate_refresh_uses_remote_when_local_cache_is_invalid() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[dict[str, Any]] = []
    invalid = SimpleNamespace(current_price=0.0, close=0.0, bid=0.0, ask=0.0)
    fresh = SimpleNamespace(
        current_price=100.0,
        close=100.0,
        bid=99.9,
        ask=100.1,
        **_current_funding_fields(),
    )

    async def feature_snapshot(_symbol: str, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return invalid if len(calls) == 1 else fresh

    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]

    result = await service._fresh_feature_vector_for_analysis("BTC/USDT")

    assert result is fresh
    assert calls[0]["block_on_remote_ticker"] is False
    assert calls[0]["allow_cached_indicator_build"] is True
    assert calls[1]["block_on_remote_ticker"] is True
    assert calls[1]["block_on_remote_indicators"] is True
    assert calls[1]["block_on_remote_derivatives"] is True
    assert calls[1]["allow_cached_indicator_build"] is False
    assert calls[0]["require_funding"] is False
    assert calls[1]["require_funding"] is True
    assert calls[1]["require_authoritative_snapshot"] is True


@pytest.mark.asyncio
async def test_final_market_candidate_refresh_only_refreshes_native_sources_for_stale_fact() -> (
    None
):
    service = TradingService.__new__(TradingService)
    calls: list[dict[str, Any]] = []
    stale = SimpleNamespace(
        current_price=100.0,
        close=100.0,
        bid=99.9,
        ask=100.1,
        indicator_snapshot_available=True,
    )
    fresh = SimpleNamespace(
        current_price=100.0,
        close=100.0,
        bid=99.9,
        ask=100.1,
        indicator_snapshot_available=True,
        **_current_funding_fields(),
    )
    stale_issue = SimpleNamespace(
        code="native_market_fact_invalid",
        details={"market_fact_reason_codes": "stale_market_fact"},
    )

    async def feature_snapshot(_symbol: str, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return stale if len(calls) == 1 else fresh

    class QualityPolicy:
        @staticmethod
        def observation_issue(candidate: Any, *, stage_label: str) -> Any | None:
            assert stage_label == "AI observation"
            return stale_issue if candidate is stale else None

    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]
    service.entry_market_data_quality = QualityPolicy()

    result = await service._fresh_feature_vector_for_analysis("BTC/USDT")

    assert result is fresh
    assert calls[0]["block_on_remote_ticker"] is False
    assert calls[0]["block_on_remote_indicators"] is False
    assert calls[0]["block_on_remote_derivatives"] is False
    assert calls[1]["block_on_remote_ticker"] is True
    assert calls[1]["block_on_remote_indicators"] is False
    assert calls[1]["block_on_remote_derivatives"] is True
    assert calls[1]["allow_cached_indicator_build"] is True
    assert calls[1]["allow_indicator_background_refresh"] is False
    assert calls[1]["allow_derivatives_background_refresh"] is False
    assert calls[0]["require_funding"] is False
    assert calls[1]["require_funding"] is True
    assert calls[1]["prioritize_native_market_data"] is True
    assert calls[1]["require_authoritative_snapshot"] is True


@pytest.mark.asyncio
async def test_market_candidate_refreshes_capture_time_native_path_before_observation() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[dict[str, Any]] = []
    stale = SimpleNamespace(
        current_price=100.0,
        close=100.0,
        bid=99.9,
        ask=100.1,
        indicator_snapshot_available=True,
        **_current_funding_fields(),
    )
    fresh = SimpleNamespace(
        current_price=100.0,
        close=100.0,
        bid=99.9,
        ask=100.1,
        indicator_snapshot_available=True,
        **_current_funding_fields(),
    )
    path_issue = SimpleNamespace(
        code="native_market_fact_invalid",
        details={
            "market_fact_reason_codes": (
                "source_consistency:recent_one_minute_price_path_missing"
            )
        },
    )

    async def feature_snapshot(_symbol: str, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return stale if len(calls) < 2 else fresh

    class QualityPolicy:
        @staticmethod
        def observation_issue(candidate: Any, *, stage_label: str) -> Any | None:
            assert stage_label == "AI observation"
            return path_issue if candidate is stale else None

        @staticmethod
        def observation_blocker(_candidate: Any, *, stage_label: str) -> None:
            assert stage_label == "AI observation"
            return None

    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]
    service.entry_market_data_quality = QualityPolicy()

    result = await service._fresh_feature_vector_for_analysis("BTC/USDT", stale)

    assert result is fresh
    assert len(calls) == 2
    assert calls[0]["block_on_remote_ticker"] is False
    assert calls[1]["block_on_remote_ticker"] is True
    assert calls[1]["block_on_remote_indicators"] is False
    assert calls[1]["block_on_remote_derivatives"] is True
    assert calls[1]["require_authoritative_snapshot"] is True


@pytest.mark.asyncio
async def test_market_candidate_prewarm_uses_bounded_priority_api() -> None:
    service = TradingService.__new__(TradingService)
    received: dict[str, Any] = {}
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )

    async def prewarm(symbols: list[str], *, timeout_seconds: float) -> dict[str, Any]:
        received["symbols"] = symbols
        received["timeout_seconds"] = timeout_seconds
        return {
            "status": "ok",
            "requested_count": len(symbols),
            "available_count": len(symbols),
            "unavailable_symbols": [],
        }

    service.data_service = SimpleNamespace(prewarm_indicator_snapshots=prewarm)

    diagnostics = await service._prewarm_market_candidate_indicators(
        ["BTC/USDT", "ETH/USDT", "BTC/USDT"]
    )

    assert received == {
        "symbols": ["BTC/USDT", "ETH/USDT"],
        "timeout_seconds": trading_service.MARKET_INDICATOR_PREWARM_TIMEOUT_SECONDS,
    }
    assert diagnostics["status"] == "ok"
    assert diagnostics["available_count"] == 2
    assert diagnostics["is_entry_permission"] is False
    assert diagnostics["changes_trading_thresholds"] is False


@pytest.mark.asyncio
async def test_background_indicator_prewarm_does_not_use_round_deadline() -> None:
    service = TradingService.__new__(TradingService)
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    received: dict[str, Any] = {}

    async def prewarm(symbols: list[str], *, timeout_seconds: float) -> dict[str, Any]:
        received["symbols"] = symbols
        received["timeout_seconds"] = timeout_seconds
        return {
            "status": "ok",
            "requested_count": len(symbols),
            "available_count": len(symbols),
            "unavailable_symbols": [],
        }

    service.data_service = SimpleNamespace(prewarm_indicator_snapshots=prewarm)

    diagnostics = await service._prewarm_market_candidate_indicators(
        ["BTC/USDT", "ETH/USDT"],
        background=True,
    )

    assert (
        received["timeout_seconds"]
        == trading_service.MARKET_BACKGROUND_INDICATOR_PREWARM_TIMEOUT_SECONDS
    )
    assert diagnostics["status"] == "ok"
    assert diagnostics["is_entry_permission"] is False


@pytest.mark.asyncio
async def test_market_candidate_prewarm_runs_in_background_queue() -> None:
    service = TradingService.__new__(TradingService)
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    service._market_indicator_prewarm_queue = []
    service._market_indicator_prewarm_task = None
    service._market_indicator_prewarm_last_diagnostics = {}
    started = asyncio.Event()
    release = asyncio.Event()

    async def prewarm(symbols: list[str], *, timeout_seconds: float) -> dict[str, Any]:
        started.set()
        await release.wait()
        return {
            "status": "ok",
            "requested_count": len(symbols),
            "available_count": len(symbols),
            "unavailable_symbols": [],
        }

    service.data_service = SimpleNamespace(prewarm_indicator_snapshots=prewarm)

    diagnostics = service._queue_market_candidate_indicator_prewarm(
        ["BTC/USDT", "ETH/USDT", "BTC/USDT"]
    )

    assert diagnostics["status"] == "queued"
    assert diagnostics["queued_count"] == 2
    await asyncio.wait_for(started.wait(), timeout=0.2)
    assert service._market_indicator_prewarm_task is not None
    assert not service._market_indicator_prewarm_task.done()
    release.set()
    await service._market_indicator_prewarm_task
    assert service._market_indicator_prewarm_last_diagnostics["background"] is True
    assert service._market_indicator_prewarm_queue == []


@pytest.mark.asyncio
async def test_market_indicator_prewarm_inserts_priority_ahead_of_backlog_only() -> None:
    service = TradingService.__new__(TradingService)
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    service._normalize_position_symbol = lambda value: str(value or "").upper()
    service._market_indicator_prewarm_queue = ["BACKLOG/USDT"]
    service._market_indicator_prewarm_task = None
    service._market_indicator_prewarm_last_diagnostics = {}
    started = asyncio.Event()
    release = asyncio.Event()

    async def prewarm(symbols: list[str], *, timeout_seconds: float) -> dict[str, Any]:
        started.set()
        await release.wait()
        return {
            "status": "ok",
            "requested_count": len(symbols),
            "available_count": len(symbols),
            "unavailable_symbols": [],
        }

    service.data_service = SimpleNamespace(prewarm_indicator_snapshots=prewarm)
    service._queue_market_candidate_indicator_prewarm(
        ["ORDINARY/USDT", "OVERDUE/USDT"],
        priority_symbols=["OVERDUE/USDT"],
    )

    assert service._market_indicator_prewarm_queue == [
        "OVERDUE/USDT",
        "BACKLOG/USDT",
        "ORDINARY/USDT",
    ]
    await asyncio.wait_for(started.wait(), timeout=0.2)
    release.set()
    await service._market_indicator_prewarm_task


@pytest.mark.asyncio
async def test_market_candidate_prewarm_backoff_normalizes_unavailable_symbols() -> None:
    service = TradingService.__new__(TradingService)
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    service._market_indicator_prewarm_queue = ["BTC/USDT"]
    service._market_indicator_prewarm_backoff = {}
    service._market_indicator_prewarm_last_diagnostics = {}
    service._normalize_position_symbol = lambda value: str(value or "").replace(
        "-SWAP", ""
    ).replace("-", "/").upper()
    started = asyncio.Event()

    async def prewarm(symbols: list[str], *, timeout_seconds: float) -> dict[str, Any]:
        started.set()
        return {
            "status": "ok",
            "requested_count": len(symbols),
            "available_count": 0,
            "unavailable_symbols": [{"symbol": "BTC-USDT-SWAP"}],
        }

    service.data_service = SimpleNamespace(prewarm_indicator_snapshots=prewarm)
    task = asyncio.create_task(service._market_indicator_prewarm_worker())
    await asyncio.wait_for(started.wait(), timeout=0.2)
    await asyncio.sleep(0)

    assert service._market_indicator_prewarm_last_diagnostics["failed_symbols"] == [
        "BTC/USDT"
    ]
    assert service._market_indicator_prewarm_queue == ["BTC/USDT"]
    assert service._market_indicator_prewarm_backoff["BTC/USDT"]["failure_count"] == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_complete_market_indicator_snapshot_does_not_need_background_prewarm() -> None:
    features = {
        "BTC/USDT": SimpleNamespace(
            indicator_snapshot_available=True,
            indicator_snapshot_stale=False,
        ),
        "ETH/USDT": SimpleNamespace(
            indicator_snapshot_available=False,
            indicator_snapshot_stale=False,
        ),
        "SOL/USDT": SimpleNamespace(
            indicator_snapshot_available=True,
            indicator_snapshot_stale=True,
        ),
    }

    prewarm_symbols = TradingService._market_indicator_prewarm_symbols(features)

    assert prewarm_symbols == ["ETH/USDT", "SOL/USDT"]


def test_fallback_market_anchor_requires_indicator_prewarm() -> None:
    features = {
        "TIA/USDT": SimpleNamespace(
            indicator_snapshot_available=True,
            indicator_snapshot_stale=False,
            indicator_snapshot_quality="fallback_market_anchor",
        ),
        "BTC/USDT": SimpleNamespace(
            indicator_snapshot_available=True,
            indicator_snapshot_stale=False,
            indicator_snapshot_quality="full",
            indicator_snapshot_reason="recent_complete_klines",
        ),
    }

    assert TradingService._market_indicator_prewarm_symbols(features) == ["TIA/USDT"]


def test_market_indicator_prewarm_prioritizes_overdue_coverage() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda value: str(value or "").upper()
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    policy = trading_service.MarketAnalysisSelectionPolicy(
        normalize_symbol=service._normalize_position_symbol,
        advantage_scorer=lambda feature: float(feature.score),
        params=trading_service.MARKET_ANALYSIS_SELECTION_PARAMS,
    )
    now = datetime.now(UTC)
    policy.history_loaded = True
    policy.remember(
        "OVERDUE/USDT",
        SimpleNamespace(current_price=100.0, score=1.0),
        observed_at=now - timedelta(minutes=45),
    )
    service.market_analysis_selector = policy

    ordered = service._prioritize_market_indicator_prewarm_symbols(
        ["FRESH/USDT", "OVERDUE/USDT", "OTHER/USDT"],
        feature_vectors={
            "FRESH/USDT": SimpleNamespace(indicator_snapshot_available=False, score=1.0),
            "OVERDUE/USDT": SimpleNamespace(indicator_snapshot_available=False, score=1.0),
            "OTHER/USDT": SimpleNamespace(indicator_snapshot_available=False, score=1.0),
        },
    )

    assert ordered == ["OVERDUE/USDT", "FRESH/USDT", "OTHER/USDT"]


def test_unselected_market_candidates_separate_hydration_from_capacity() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda value: str(value or "").upper()
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )

    diagnostics = service._defer_unselected_market_candidates(
        {
            "READY/USDT": SimpleNamespace(indicator_snapshot_available=True),
            "PENDING/USDT": SimpleNamespace(indicator_snapshot_available=False),
            "SELECTED/USDT": SimpleNamespace(indicator_snapshot_available=False),
        },
        selected_keys={"SELECTED/USDT"},
        cooldown_excluded_keys=set(),
    )

    assert diagnostics == {
        "indicator_hydration_unavailable": ["PENDING/USDT"],
        "shortlist_capacity": ["READY/USDT"],
    }
    assert (
        service.market_analysis_defer_tracker.candidates["PENDING/USDT"].reason
        == "indicator_hydration_unavailable"
    )
    assert service.market_analysis_defer_tracker.candidates["READY/USDT"].reason == (
        "shortlist_capacity"
    )


@pytest.mark.asyncio
async def test_prewarmed_market_candidates_are_hydrated_from_full_indicators() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[tuple[str, dict[str, Any]]] = []
    full = SimpleNamespace(
        symbol="BTC/USDT",
        current_price=100.0,
        close=100.0,
        indicator_snapshot_available=True,
        indicator_snapshot_quality="full",
    )
    unavailable = SimpleNamespace(
        symbol="ETH/USDT",
        current_price=200.0,
        close=200.0,
        indicator_snapshot_available=False,
        indicator_snapshot_reason="candidate_indicator_prewarm_timeout",
    )

    async def feature_snapshot(symbol: str, **kwargs: Any) -> Any:
        calls.append((symbol, dict(kwargs)))
        return full if symbol == "BTC/USDT" else unavailable

    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]

    hydrated, diagnostics = await service._hydrate_prewarmed_market_candidates(
        {
            "BTC/USDT": SimpleNamespace(current_price=100.0),
            "ETH/USDT": SimpleNamespace(current_price=200.0),
        }
    )

    assert hydrated == {"BTC/USDT": full, "ETH/USDT": unavailable}
    assert diagnostics["status"] == "ok"
    assert diagnostics["hydrated_count"] == 2
    assert diagnostics["observation_only_symbols"] == ["ETH/USDT"]
    assert diagnostics["unavailable_symbols"] == []
    assert unavailable.market_data_observation_only is True
    assert unavailable.indicator_hydration_pending is True
    assert all(kwargs["block_on_remote_indicators"] is False for _symbol, kwargs in calls)
    assert all(kwargs["prioritize_indicator_build"] is True for _symbol, kwargs in calls)


@pytest.mark.asyncio
async def test_pending_indicator_snapshot_rechecks_local_cache_in_same_round() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[tuple[str, dict[str, Any]]] = []

    async def feature_snapshot(symbol: str, **_kwargs: Any) -> Any:
        calls.append((symbol, dict(_kwargs)))
        return SimpleNamespace(
            symbol=symbol,
            current_price=100.0,
            close=100.0,
            indicator_snapshot_available=True,
        )

    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]

    hydrated, diagnostics = await service._hydrate_prewarmed_market_candidates(
        {
            "BTC/USDT": SimpleNamespace(
                current_price=100.0,
                indicator_snapshot_available=False,
                indicator_snapshot_reason="indicator_snapshot_build_in_progress",
            )
        }
    )

    assert list(hydrated) == ["BTC/USDT"]
    assert hydrated["BTC/USDT"].indicator_snapshot_available is True
    assert diagnostics["prewarmed_indicator_cache_symbols"] == ["BTC/USDT"]
    assert diagnostics["observation_only_symbols"] == []
    assert diagnostics["unavailable_symbols"] == []
    assert len(calls) == 1
    assert calls[0][0] == "BTC/USDT"
    assert calls[0][1]["block_on_remote_indicators"] is False
    assert calls[0][1]["allow_indicator_background_refresh"] is False


@pytest.mark.asyncio
async def test_prewarm_hydration_reuses_existing_complete_snapshot() -> None:
    service = TradingService.__new__(TradingService)
    existing = SimpleNamespace(
        symbol="BTC/USDT",
        current_price=100.0,
        close=100.0,
        indicator_snapshot_available=True,
    )
    unavailable = SimpleNamespace(
        symbol="BTC/USDT",
        current_price=100.0,
        close=100.0,
        indicator_snapshot_available=False,
        indicator_snapshot_reason="background_prewarm_pending",
    )

    async def feature_snapshot(_symbol: str, **_kwargs: Any) -> Any:
        return unavailable

    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]

    hydrated, diagnostics = await service._hydrate_prewarmed_market_candidates(
        {"BTC/USDT": existing}
    )

    assert hydrated == {"BTC/USDT": existing}
    assert diagnostics["status"] == "ok"
    assert diagnostics["reused_existing_full_snapshot_count"] == 1


@pytest.mark.asyncio
async def test_final_market_candidate_refresh_defers_market_data_quality_failure() -> None:
    service = TradingService.__new__(TradingService)
    fresh = SimpleNamespace(
        current_price=100.0,
        close=100.0,
        bid=99.9,
        ask=100.1,
        indicator_snapshot_available=True,
        **_current_funding_fields(),
    )
    fallback = SimpleNamespace(
        current_price=99.0,
        close=99.0,
        bid=98.9,
        ask=99.1,
        indicator_snapshot_available=True,
    )

    class QualityPolicy:
        def observation_issue(self, vector: Any, *, stage_label: str) -> Any:
            assert vector is fresh
            assert stage_label == "AI observation"
            return SimpleNamespace(code="short_cycle_features_missing")

    async def feature_snapshot(symbol: str, **kwargs: Any) -> Any:
        assert symbol == "ATOM/USDT"
        return fresh

    service.entry_market_data_quality = QualityPolicy()  # type: ignore[assignment]
    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]

    result = await service._fresh_feature_vector_for_analysis("ATOM/USDT", fallback)

    assert result is fresh
    assert result.market_data_observation_only is True
    assert result.market_data_observation_reasons == ["short_cycle_features_missing"]


def test_coverage_priority_prewarm_keeps_due_pending_symbols_in_order() -> None:
    selected = TradingService._market_coverage_priority_prewarm_symbols(
        ["READY/USDT", "OVERDUE/USDT", "OVERDUE/USDT", "SECOND/USDT"],
        ["SECOND/USDT", "OVERDUE/USDT", "OTHER/USDT"],
        limit=2,
    )

    assert selected == ["OVERDUE/USDT", "SECOND/USDT"]


def test_market_analysis_order_puts_coverage_symbols_first() -> None:
    ordered = TradingService._order_market_analysis_candidates_for_coverage(
        {
            "ADVANTAGE/USDT": object(),
            "SATS/USDT": object(),
            "OTHER/USDT": object(),
            "NEIRO/USDT": object(),
        },
        ["NEIRO/USDT", "SATS/USDT"],
        ["SATS/USDT"],
    )

    assert list(ordered) == [
        "SATS/USDT",
        "ADVANTAGE/USDT",
        "OTHER/USDT",
        "NEIRO/USDT",
    ]


@pytest.mark.asyncio
async def test_final_market_candidate_defers_when_indicators_remain_unavailable() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[dict[str, Any]] = []
    unavailable = SimpleNamespace(
        current_price=100.0,
        close=100.0,
        bid=99.9,
        ask=100.1,
        indicator_snapshot_available=False,
        indicator_snapshot_reason="indicator_cached_source_delivery_unobserved",
    )

    async def feature_snapshot(_symbol: str, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return unavailable

    class QualityPolicy:
        @staticmethod
        def observation_issue(_vector: Any, *, stage_label: str) -> Any:
            assert stage_label == "AI observation"
            return SimpleNamespace(code="indicator_snapshot_unavailable")

        @staticmethod
        def observation_blocker(_vector: Any, *, stage_label: str) -> None:
            assert stage_label == "AI observation"
            return None

    service.entry_market_data_quality = QualityPolicy()  # type: ignore[assignment]
    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]

    result = await service._fresh_feature_vector_for_analysis("BTC/USDT", unavailable)

    assert result is None
    assert len(calls) == 2
    assert calls[0]["block_on_remote_ticker"] is False
    assert calls[1]["block_on_remote_ticker"] is True
    assert calls[1]["block_on_remote_indicators"] is True


@pytest.mark.asyncio
async def test_final_market_candidate_refresh_reuses_complete_fallback_after_timeout() -> None:
    service = TradingService.__new__(TradingService)
    fallback = SimpleNamespace(
        current_price=99.0,
        close=99.0,
        bid=98.9,
        ask=99.1,
        **_current_funding_fields(),
    )
    calls = 0

    async def feature_snapshot(_symbol: str, **_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        raise TimeoutError("bounded refresh timeout")

    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]

    result = await service._fresh_feature_vector_for_analysis("ATOM/USDT", fallback)

    assert result is fallback
    assert calls == 2
    assert result.feature_refresh_fallback_used is True
    assert result.feature_refresh_fallback_reason == "authoritative_refresh_timeout"


@pytest.mark.asyncio
async def test_final_market_candidate_refresh_does_not_reuse_incomplete_fallback() -> None:
    service = TradingService.__new__(TradingService)
    fallback = SimpleNamespace(
        current_price=99.0,
        close=99.0,
        bid=98.9,
        ask=99.1,
    )

    async def feature_snapshot(_symbol: str, **_kwargs: Any) -> Any:
        raise TimeoutError("bounded refresh timeout")

    service._get_feature_vector_snapshot = feature_snapshot  # type: ignore[method-assign]

    result = await service._fresh_feature_vector_for_analysis("ATOM/USDT", fallback)

    assert result is None


def test_auto_scan_feature_fetch_early_quorum_is_market_only() -> None:
    service = TradingService.__new__(TradingService)
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    service._last_auto_feature_fetch_budget_diagnostics = {
        "selected_market_feature_fetch_count": 48,
    }

    met, diagnostics = service._auto_scan_feature_fetch_early_quorum(
        completed_valid_count=16,
        total_fetch_count=48,
        configured_limit=8,
        run_market_analysis=True,
        run_position_analysis=False,
    )
    assert met is True
    assert diagnostics["quorum"] == 16
    assert diagnostics["is_entry_gate"] is False
    assert diagnostics["budget_ready_quorum"] == 8
    assert diagnostics["budget_ready_met"] is True

    near_met, near_diagnostics = service._auto_scan_feature_fetch_early_quorum(
        completed_valid_count=15,
        total_fetch_count=48,
        configured_limit=8,
        run_market_analysis=True,
        run_position_analysis=False,
    )
    assert near_met is True
    assert near_diagnostics["exact_met"] is False
    assert near_diagnostics["near_quorum_met"] is True
    assert near_diagnostics["near_quorum"] == 15
    assert near_diagnostics["budget_ready_met"] is True

    budget_ready_met, budget_ready_diagnostics = service._auto_scan_feature_fetch_early_quorum(
        completed_valid_count=8,
        total_fetch_count=48,
        configured_limit=8,
        run_market_analysis=True,
        run_position_analysis=False,
    )
    assert budget_ready_met is True
    assert budget_ready_diagnostics["exact_met"] is False
    assert budget_ready_diagnostics["near_quorum_met"] is False
    assert budget_ready_diagnostics["budget_ready_met"] is True

    not_met, _diagnostics = service._auto_scan_feature_fetch_early_quorum(
        completed_valid_count=7,
        total_fetch_count=48,
        configured_limit=8,
        run_market_analysis=True,
        run_position_analysis=False,
    )
    assert not_met is False

    position_scope_met, position_scope_diagnostics = service._auto_scan_feature_fetch_early_quorum(
        completed_valid_count=48,
        total_fetch_count=48,
        configured_limit=8,
        run_market_analysis=True,
        run_position_analysis=True,
    )
    assert position_scope_met is False
    assert position_scope_diagnostics["eligible"] is False


@pytest.mark.asyncio
async def test_entry_pause_state_is_separate_from_market_analysis_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._new_pair_pause_reasons = {}
    service._entry_pause_reasons = {}
    events: list[tuple[str, str]] = []

    async def log_event(event_type: str, _symbol: str, message: str, _model: str, **_kwargs: Any) -> None:
        events.append((event_type, message))

    monkeypatch.setattr(service, "_log_risk_event", log_event)
    await service._record_new_pair_pause_state("ensemble_trader", "市场数据暂停")
    await service._record_entry_pause_state("ensemble_trader", "账户暂停开仓")

    assert service._new_pair_pause_reasons == {"ensemble_trader": "市场数据暂停"}
    assert service._entry_pause_reasons == {"ensemble_trader": "账户暂停开仓"}
    assert {event[0] for event in events} == {
        "new_pair_analysis_paused",
        "new_entry_execution_paused",
    }

    await service._record_entry_pause_state("ensemble_trader", None)
    assert service._new_pair_pause_reasons == {"ensemble_trader": "市场数据暂停"}
    assert service._entry_pause_reasons == {}


def test_market_defer_snapshot_stays_monitoring_when_account_is_paused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._new_pair_pause_reasons = {}
    service._last_market_analysis_selection_diagnostics = {
        "generated_at": datetime.now(UTC).isoformat(),
        "coverage_due_symbols": [],
    }
    monkeypatch.setattr(mode_manager, "_paused", True)
    monkeypatch.setattr(mode_manager, "_load_state_from_disk", lambda: None)

    snapshot = service._market_defer_snapshot()

    assert snapshot["monitoring_active"] is True
    assert snapshot["coverage_window_evaluable"] is True


async def _async_value(value: Any) -> Any:
    return value


@pytest.mark.asyncio
async def test_shadow_backtest_maintenance_runs_in_background_for_market_round() -> None:
    service = TradingService.__new__(TradingService)
    started = asyncio.Event()
    release = asyncio.Event()
    limits: list[int] = []

    class SlowShadowBacktestService:
        async def update_due(self, limit: int = 200) -> int:
            limits.append(limit)
            started.set()
            await release.wait()
            return 7

    service.shadow_backtest_service = SlowShadowBacktestService()
    service._shadow_backtest_update_task = None
    results: dict[str, Any] = {}

    await service._update_shadow_backtests_for_round(
        analysis_scope="market",
        results=results,
    )

    assert results["shadow_backtest_maintenance"]["started_in_background"] is True
    assert results["shadow_backtest_maintenance"]["is_entry_gate"] is False
    assert results["shadow_backtest_maintenance"]["update_limit"] == (
        trading_service.SHADOW_BACKTEST_MARKET_BACKGROUND_UPDATE_LIMIT
    )
    assert service._shadow_backtest_update_task is not None
    await asyncio.wait_for(started.wait(), timeout=1.0)
    assert limits == [trading_service.SHADOW_BACKTEST_MARKET_BACKGROUND_UPDATE_LIMIT]

    release.set()
    await asyncio.wait_for(service._shadow_backtest_update_task, timeout=1.0)
    await asyncio.sleep(0)

    status = service._shadow_backtest_maintenance_status()
    assert status["running"] is False
    assert status["last_completed_count"] == 7
    assert status["success_count"] == 1
    assert status["failure_count"] == 0


def test_shadow_market_maintenance_batch_matches_bounded_recovery_size() -> None:
    assert (
        trading_service.SHADOW_BACKTEST_MARKET_BACKGROUND_UPDATE_LIMIT
        == trading_service.SHADOW_BACKTEST_MARKET_RECOVERY_LIMIT
        == 4
    )


@pytest.mark.asyncio
async def test_shadow_backtest_maintenance_reuses_running_background_task() -> None:
    service = TradingService.__new__(TradingService)
    release = asyncio.Event()
    calls = 0

    class SlowShadowBacktestService:
        async def update_due(self, limit: int = 200) -> int:
            nonlocal calls
            calls += 1
            await release.wait()
            return 1

    service.shadow_backtest_service = SlowShadowBacktestService()
    service._shadow_backtest_update_task = None
    first_results: dict[str, Any] = {}
    second_results: dict[str, Any] = {}

    await service._update_shadow_backtests_for_round(
        analysis_scope="market",
        results=first_results,
    )
    await asyncio.sleep(0)
    await service._update_shadow_backtests_for_round(
        analysis_scope="market",
        results=second_results,
    )

    assert calls == 1
    assert second_results["shadow_backtest_maintenance"]["running"] is True
    assert "started_in_background" not in second_results["shadow_backtest_maintenance"]

    release.set()
    await asyncio.wait_for(service._shadow_backtest_update_task, timeout=1.0)


@pytest.mark.asyncio
async def test_shadow_sample_recovery_uses_bounded_small_batch() -> None:
    service = TradingService.__new__(TradingService)
    recovery_calls: list[dict[str, Any]] = []
    order: list[str] = []

    class ShadowBacktestService:
        async def recover_missing_market_samples(self, **kwargs: Any) -> dict[str, int]:
            order.append("recover")
            recovery_calls.append(kwargs)
            return {"scanned": 0, "recovered": 0, "failed": 0}

        async def update_due(self, limit: int = 200) -> int:
            order.append("settle")
            return 0

    service.shadow_backtest_service = ShadowBacktestService()
    service._market_shadow_sample_recovery_next_allowed_at = None
    service._market_shadow_sample_recovery_last_result = None
    service._market_shadow_sample_recovery_last_started_at = None
    service._market_shadow_sample_recovery_throttled_count = 0

    assert await service._run_shadow_backtest_update(limit=1) == 0

    assert recovery_calls == [{
        "lookback_minutes": trading_service.SHADOW_BACKTEST_MARKET_RECOVERY_LOOKBACK_MINUTES,
        "limit": 4,
    }]
    assert service._market_shadow_sample_recovery_last_result["scan_limit"] == 4
    assert order == ["settle", "recover"]


@pytest.mark.asyncio
async def test_shadow_scheduler_collects_without_waiting_for_market_round(monkeypatch) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._shadow_backtest_update_task = None
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    class ShadowBacktestService:
        async def update_due(self, limit=200):
            calls.append(limit)
            started.set()
            await release.wait()
            return 1

    service.shadow_backtest_service = ShadowBacktestService()
    monkeypatch.setattr(trading_service, "SHADOW_BACKTEST_MARKET_UPDATE_INTERVAL_SECONDS", 0.001)
    scheduler = asyncio.create_task(service._shadow_backtest_maintenance_loop())
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        await service._update_shadow_backtests_for_round(analysis_scope="market", results={})
        assert calls == [trading_service.SHADOW_BACKTEST_MARKET_BACKGROUND_UPDATE_LIMIT]
        assert service._shadow_backtest_maintenance_status()["scheduler"] == (
            "independent_periodic_single_flight"
        )
    finally:
        service._running = False
        await asyncio.wait_for(scheduler, timeout=1)
        release.set()
        if service._shadow_backtest_update_task is not None:
            await asyncio.wait_for(service._shadow_backtest_update_task, timeout=1)


@pytest.mark.asyncio
async def test_market_shadow_sample_write_is_queued_without_blocking_round() -> None:
    service = TradingService.__new__(TradingService)
    started = asyncio.Event()
    release = asyncio.Event()
    completed = asyncio.Event()

    class SlowShadowBacktestService:
        async def create(self, *_args: Any, **_kwargs: Any) -> None:
            started.set()
            await release.wait()
            completed.set()
            return True

    service.shadow_backtest_service = SlowShadowBacktestService()
    started_at = asyncio.get_running_loop().time()
    queued = await service._persist_market_shadow_sample(
        decision_id=9,
        decision=_decision(Action.HOLD),
        feature_vector=SimpleNamespace(symbol="BTC/USDT", current_price=100.0),
        model_mode="paper",
        local_ai_tools_context={},
    )

    assert queued is True
    assert asyncio.get_running_loop().time() - started_at < 0.1
    await asyncio.wait_for(started.wait(), timeout=0.2)
    assert not completed.is_set()

    release.set()
    await asyncio.wait_for(completed.wait(), timeout=0.2)
    await asyncio.sleep(0)
    assert service._market_shadow_sample_write_success_count == 1
    assert service._market_shadow_sample_write_failure_count == 0
    worker = service._market_shadow_sample_worker_task
    assert worker is not None
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker


@pytest.mark.asyncio
async def test_okx_executor_initialization_cancellation_does_not_publish_partial_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._okx_paper = None
    service._okx_live = None
    service._okx_executor_init_locks = {}
    shutdown_called = asyncio.Event()
    initialize_started = asyncio.Event()

    class SlowExecutor:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def initialize(self) -> None:
            initialize_started.set()
            await asyncio.Event().wait()

        async def shutdown(self) -> None:
            shutdown_called.set()

    monkeypatch.setattr(trading_service, "OKXExecutor", SlowExecutor)
    task = asyncio.create_task(service._get_okx_executor_for_mode("paper"))
    await asyncio.wait_for(initialize_started.wait(), timeout=0.2)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(task, timeout=0.01)

    assert service._okx_paper is None
    await asyncio.wait_for(shutdown_called.wait(), timeout=0.2)


@pytest.mark.asyncio
@pytest.mark.parametrize("consumer", ["market", "shadow_settlement"])
async def test_execution_cost_facts_use_isolated_read_only_fallback(
    monkeypatch: pytest.MonkeyPatch,
    consumer: str,
) -> None:
    primary_calls: list[str] = []

    async def primary(_service: TradingService, _mode: str) -> dict[str, Any]:
        primary_calls.append("primary")
        if consumer == "shadow_settlement":
            raise ValueError("account_fee_source_after_receipt")
        raise TimeoutError("busy shared executor")

    monkeypatch.setattr(TradingService, "_shadow_execution_cost_facts", primary)
    lifecycle: list[str] = []

    class IsolatedExecutor:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs == {"mode": "paper", "load_markets_on_initialize": False}
            lifecycle.append("constructed")

        async def initialize(self) -> None:
            lifecycle.append("initialized")

        async def fetch_account_fee_snapshot(self) -> dict[str, Any]:
            lifecycle.append("fetched")
            return {
                "taker_fee_rate": 0.0004,
                "account_fee_received_at": "2026-10-25T03:09:01+00:00",
            }

        async def shutdown(self) -> None:
            lifecycle.append("shutdown")

    monkeypatch.setattr(trading_service, "OKXExecutor", IsolatedExecutor)

    if consumer == "shadow_settlement":
        service = TradingService(trading_service.ModelRegistry(), trading_service.DataService())
        provider = service.shadow_backtest_service.execution_cost_facts_provider
        assert provider is not None
    else:
        service = TradingService.__new__(TradingService)
        provider = service._market_execution_cost_facts
    facts = await provider("paper")

    assert facts["taker_fee_rate"] == pytest.approx(0.0004)
    assert primary_calls == ["primary"]
    assert lifecycle == ["constructed", "initialized", "fetched", "shutdown"]


@pytest.mark.asyncio
async def test_market_execution_cost_facts_keep_fail_closed_when_fallback_has_no_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)

    async def primary(_mode: str) -> dict[str, Any]:
        raise TimeoutError("busy shared executor")

    service._shadow_execution_cost_facts = primary  # type: ignore[method-assign]

    class IncompleteExecutor:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def initialize(self) -> None:
            return None

        async def fetch_account_fee_snapshot(self) -> dict[str, Any]:
            return {"taker_fee_rate": 0.0004}

        async def shutdown(self) -> None:
            return None

    monkeypatch.setattr(trading_service, "OKXExecutor", IncompleteExecutor)

    assert await service._market_execution_cost_facts("paper") == {}


@pytest.mark.asyncio
async def test_stale_entry_maintenance_runs_in_background_for_market_round() -> None:
    service = TradingService.__new__(TradingService)
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    class SlowStaleEntryExpirer:
        async def expire(self) -> int:
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return 5

    service.stale_entry_candidate_expirer = SlowStaleEntryExpirer()
    service._stale_entry_expire_task = None
    results: dict[str, Any] = {}

    await service._update_stale_entry_candidates_for_round(results=results)

    assert results["stale_entry_maintenance"]["started_in_background"] is True
    assert results["stale_entry_maintenance"]["is_entry_gate"] is False
    assert service._stale_entry_expire_task is not None
    await asyncio.wait_for(started.wait(), timeout=1.0)
    assert calls == 1

    release.set()
    await asyncio.wait_for(service._stale_entry_expire_task, timeout=1.0)
    await asyncio.sleep(0)

    status = service._stale_entry_candidate_maintenance_status()
    assert status["running"] is False
    assert status["last_expired_count"] == 5
    assert status["success_count"] == 1
    assert status["failure_count"] == 0


@pytest.mark.asyncio
async def test_stale_entry_maintenance_reuses_running_background_task() -> None:
    service = TradingService.__new__(TradingService)
    release = asyncio.Event()
    calls = 0

    class SlowStaleEntryExpirer:
        async def expire(self) -> int:
            nonlocal calls
            calls += 1
            await release.wait()
            return 1

    service.stale_entry_candidate_expirer = SlowStaleEntryExpirer()
    service._stale_entry_expire_task = None
    first_results: dict[str, Any] = {}
    second_results: dict[str, Any] = {}

    await service._update_stale_entry_candidates_for_round(results=first_results)
    await asyncio.sleep(0)
    await service._update_stale_entry_candidates_for_round(results=second_results)

    assert calls == 1
    assert second_results["stale_entry_maintenance"]["running"] is True
    assert "started_in_background" not in second_results["stale_entry_maintenance"]

    release.set()
    await asyncio.wait_for(service._stale_entry_expire_task, timeout=1.0)


@pytest.mark.asyncio
async def test_memory_context_merges_vector_memory_soft_feedback(monkeypatch) -> None:
    service = TradingService.__new__(TradingService)

    class FakeExpertMemoryService:
        async def context(self, symbol):
            return {
                "memory_feedback": {
                    "enabled": True,
                    "preferred_side_by_memory": "long",
                }
            }

    class FakeVectorMemoryService:
        async def search(self, query, *, top_k=8, symbol="", kind=""):
            assert "BTC/USDT" in query
            assert symbol == "BTC/USDT"
            return {
                "enabled": True,
                "status": "ok",
                "hits": [
                    {
                        "score": 0.71,
                        "action": "long",
                        "outcome": "loss",
                        "pnl_pct": -0.6,
                    }
                ],
            }

    service.expert_memory_service = FakeExpertMemoryService()
    monkeypatch.setattr("services.trading_service.settings.vector_memory_enabled", True)
    monkeypatch.setattr(
        "services.trading_service.get_vector_memory_service",
        lambda: FakeVectorMemoryService(),
    )

    context = await service._memory_context_with_vector_feedback("BTC/USDT")

    vector = context["memory_feedback"]["vector_memory"]
    assert vector["status"] == "ok"
    assert vector["matched_count"] == 1
    assert vector["is_hard_gate"] is False
    assert "硬拦截" in vector["policy"]
    assert context["vector_memory_feedback"] == vector


def _noop_reconcile_close_boundaries() -> dict[str, Any]:
    async def find_exchange_close_fill(_pos):
        return {}

    async def fresh_feature_vector(_symbol):
        return None

    def market_value(source, key):
        if isinstance(source, dict):
            return source.get(key)
        return getattr(source, key, None)

    async def entry_fee(_session, _pos, _close_qty):
        return 0.0

    async def log_close_decision(**_kwargs):
        return None

    async def record_reflection(*_args, **_kwargs):
        return None

    return {
        "exchange_close_fill_finder": find_exchange_close_fill,
        "fresh_feature_vector_provider": fresh_feature_vector,
        "market_value_reader": market_value,
        "entry_fee_provider": entry_fee,
        "exchange_sync_close_decision_logger": log_close_decision,
        "trade_reflection_recorder": record_reflection,
        "position_margin_calculator": lambda _notional, _leverage: 0.0,
        "memory_position_remover": lambda _model_name, _symbol, _side: None,
    }


@pytest.mark.asyncio
async def test_analysis_services_call_their_own_scope():
    calls: list[tuple[Any, ...]] = []

    async def run_once(scope):
        calls.append(scope)
        return {"scope": scope}

    market = MarketAnalysisService(run_once_provider=run_once)
    position = PositionReviewService(run_once_provider=run_once)

    assert await market.run_once() == {"scope": "market"}
    assert await position.run_once() == {"scope": "position"}
    assert calls == ["market", "position"]


@pytest.mark.asyncio
async def test_analysis_service_loop_uses_injected_lifecycle_boundary():
    calls: list[str] = []
    running = True

    async def run_once(scope):
        nonlocal running
        calls.append(scope)
        running = False
        return {"scope": scope}

    service = MarketAnalysisService(
        run_once_provider=run_once,
        is_running_provider=lambda: running,
    )
    service.initial_delay_seconds = 0.0

    await service.loop(0.0)

    assert calls == ["market"]


@pytest.mark.asyncio
async def test_analysis_service_loop_keeps_fixed_rate_after_short_round(monkeypatch):
    calls: list[str] = []
    running = True
    sleeps: list[float] = []
    now = 100.0

    async def fake_sleep(seconds: float) -> None:
        nonlocal running
        sleeps.append(seconds)
        if len(sleeps) > 1:
            running = False

    async def run_once(scope):
        nonlocal now
        calls.append(scope)
        now += 7.0
        return {"scope": scope}

    service = MarketAnalysisService(
        run_once_provider=run_once,
        is_running_provider=lambda: running,
    )
    service.initial_delay_seconds = 0.0
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    await service.loop(lambda: 10.0)

    assert calls == ["market"]
    assert sleeps[0] == 0.0
    assert sleeps[1] == pytest.approx(10.0, abs=0.01)


@pytest.mark.asyncio
async def test_analysis_service_loop_resets_after_overrun_without_tight_catchup(monkeypatch):
    calls: list[str] = []
    sleeps: list[float] = []
    running = True
    clock = 100.0

    async def fake_sleep(seconds: float) -> None:
        nonlocal clock, running
        sleeps.append(seconds)
        clock += seconds
        if len(sleeps) > 1:
            running = False

    async def run_once(scope: str) -> dict[str, str]:
        nonlocal clock
        calls.append(scope)
        clock += 12.0
        return {"scope": scope}

    service = MarketAnalysisService(
        run_once_provider=run_once,
        is_running_provider=lambda: running,
    )
    service.initial_delay_seconds = 0.0
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(
        asyncio,
        "get_running_loop",
        lambda: SimpleNamespace(time=lambda: clock),
    )

    await service.loop(lambda: 10.0)

    assert calls == ["market"]
    assert sleeps == [0.0, pytest.approx(10.0, abs=0.01)]


@pytest.mark.asyncio
async def test_market_analysis_loop_keeps_stage_budget_separate_from_outer_watchdog(monkeypatch):
    calls: list[str] = []
    completed: list[str] = []
    running = True
    sleeps: list[float] = []
    original_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        nonlocal running
        sleeps.append(seconds)
        if len(sleeps) > 1:
            running = False

    async def run_once(scope):
        calls.append(scope)
        await original_sleep(0.03)
        completed.append(scope)
        return {"scope": scope}

    service = MarketAnalysisService(
        run_once_provider=run_once,
        is_running_provider=lambda: running,
        time_budget_provider=lambda: 0.05,
    )
    service.initial_delay_seconds = 0.0
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    await service.loop(lambda: 30.0)

    assert calls == ["market"]
    assert completed == ["market"]
    assert sleeps[0] == 0.0
    assert sleeps[1] == pytest.approx(30.0, abs=0.1)


@pytest.mark.asyncio
async def test_analysis_loop_cancels_a_stuck_round_and_releases_scheduler(monkeypatch):
    calls: list[str] = []
    running = True
    sleeps: list[float] = []
    first_started = asyncio.Event()

    async def fake_sleep(seconds: float) -> None:
        nonlocal running
        sleeps.append(seconds)
        if len(sleeps) > 1:
            running = False

    async def run_once(scope: str):
        calls.append(scope)
        first_started.set()
        await asyncio.Event().wait()

    service = MarketAnalysisService(
        run_once_provider=run_once,
        is_running_provider=lambda: running,
        time_budget_provider=lambda: 0.01,
    )
    service.initial_delay_seconds = 0.0
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    await service.loop(lambda: 30.0)

    assert first_started.is_set()
    assert calls == ["market"]
    assert sleeps[0] == 0.0
    assert sleeps[1] == pytest.approx(30.0, abs=0.1)


@pytest.mark.asyncio
async def test_analysis_loop_detaches_stubborn_cancel_cleanup_and_releases_scheduler(
    monkeypatch,
):
    running = True
    sleeps: list[float] = []
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    original_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        nonlocal running
        sleeps.append(seconds)
        if len(sleeps) > 1:
            running = False

    async def stubborn_round(_scope: str) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cleanup_started.set()
            await release_cleanup.wait()
            raise

    service = MarketAnalysisService(
        run_once_provider=stubborn_round,
        is_running_provider=lambda: running,
        time_budget_provider=lambda: 0.01,
    )
    service.initial_delay_seconds = 0.0
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    await service.loop(lambda: 30.0)

    assert cleanup_started.is_set()
    assert sleeps[0] == 0.0
    assert sleeps[1] == pytest.approx(30.0, abs=0.1)

    # Let the detached round finish so the test leaves no pending task behind.
    release_cleanup.set()
    await original_sleep(0)


@pytest.mark.asyncio
async def test_analysis_loop_marks_watchdog_cancellation_before_canceling_round(monkeypatch):
    running = True
    reasons: list[str | None] = []
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        nonlocal running
        sleeps.append(seconds)
        if len(sleeps) > 1:
            running = False

    async def run_once(_scope: str) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            state = round_cancellation_state.get()
            reasons.append(state.reason if state else None)
            raise

    service = PositionReviewService(
        run_once_provider=run_once,
        is_running_provider=lambda: running,
        round_watchdog_provider=lambda: 0.01,
    )
    service.initial_delay_seconds = 0.0
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    await service.loop(lambda: 30.0)

    assert reasons == ["watchdog"]
    assert sleeps[1] == pytest.approx(30.0, abs=0.1)


@pytest.mark.asyncio
async def test_analysis_loop_marks_shutdown_cancellation_without_reporting_external_cancel():
    running = True
    started = asyncio.Event()
    reasons: list[str | None] = []

    async def run_once(_scope: str) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            state = round_cancellation_state.get()
            reasons.append(state.reason if state else None)
            raise

    service = PositionReviewService(
        run_once_provider=run_once,
        is_running_provider=lambda: running,
        round_watchdog_provider=lambda: 30.0,
    )
    service.initial_delay_seconds = 0.0
    task = asyncio.create_task(service.loop(lambda: 30.0))
    await started.wait()
    running = False
    task.cancel()
    await task

    assert reasons == ["shutdown"]


@pytest.mark.asyncio
async def test_analysis_service_loop_continues_after_internal_round_cancellation(monkeypatch):
    calls: list[str] = []
    running = True
    sleeps: list[float] = []
    clock = 100.0

    async def fake_sleep(seconds: float) -> None:
        nonlocal clock, running
        sleeps.append(seconds)
        clock += seconds
        if len(calls) >= 2 and len(sleeps) > 2:
            running = False

    async def run_once(scope):
        calls.append(scope)
        if len(calls) == 1:
            raise asyncio.CancelledError()
        return {"scope": scope}

    service = PositionReviewService(
        run_once_provider=run_once,
        is_running_provider=lambda: running,
        round_watchdog_provider=lambda: 30.0,
    )
    service.initial_delay_seconds = 0.0
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(
        asyncio,
        "get_running_loop",
        lambda: SimpleNamespace(time=lambda: clock),
    )

    await service.loop(lambda: 30.0)

    assert calls == ["position", "position"]
    assert sleeps == [0.0, 30.0, 30.0]


@pytest.mark.asyncio
async def test_position_review_loop_keeps_stage_timeout_separate_from_round_watchdog(
    monkeypatch,
):
    calls: list[str] = []
    completed: list[str] = []
    running = True
    sleeps: list[float] = []
    original_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        nonlocal running
        sleeps.append(seconds)
        if len(sleeps) > 1:
            running = False

    async def run_once(scope):
        calls.append(scope)
        await original_sleep(0.03)
        completed.append(scope)
        return {"scope": scope}

    service = PositionReviewService(
        run_once_provider=run_once,
        is_running_provider=lambda: running,
        timeout_provider=lambda: 0.001,
        round_watchdog_provider=lambda: 0.001,
    )
    service.initial_delay_seconds = 0.0
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    await service.loop(lambda: 30.0)

    assert calls == ["position"]
    assert completed == ["position"]
    assert sleeps[0] == 0.0
    assert sleeps[1] == pytest.approx(30.0, abs=0.1)


def test_position_review_batch_timeout_scales_with_selected_groups() -> None:
    service = PositionReviewService(timeout_provider=lambda: 2.0)

    assert service._review_positions_timeout_seconds(1) == pytest.approx(6.0)
    assert service._review_positions_timeout_seconds(4) == pytest.approx(16.0)
    assert service._review_positions_timeout_seconds(20) == pytest.approx(70.0)


@pytest.mark.asyncio
async def test_position_review_loop_without_round_watchdog_does_not_use_stage_timeout(
    monkeypatch,
):
    calls: list[str] = []
    running = True
    sleeps: list[float] = []
    original_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        nonlocal running
        sleeps.append(seconds)
        if len(sleeps) > 1:
            running = False

    async def run_once(scope):
        calls.append(scope)
        await original_sleep(0.02)
        return {"scope": scope}

    service = PositionReviewService(
        run_once_provider=run_once,
        is_running_provider=lambda: running,
        timeout_provider=lambda: 0.001,
    )
    service.initial_delay_seconds = 0.0
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    await service.loop(lambda: 30.0)

    assert calls == ["position"]
    assert sleeps[0] == 0.0
    assert sleeps[1] == pytest.approx(30.0, abs=0.1)


@pytest.mark.asyncio
async def test_analysis_service_loop_fails_fast_without_lifecycle_boundary():
    async def run_once(_scope):
        return None

    service = MarketAnalysisService(run_once_provider=run_once)
    service.initial_delay_seconds = 0.0

    with pytest.raises(RuntimeError, match="is_running_provider"):
        await service.loop(0.0)


def test_analysis_services_do_not_keep_legacy_orchestrator_reference():
    market = MarketAnalysisService(run_once_provider=lambda _scope: None)
    position = PositionReviewService(run_once_provider=lambda _scope: None)

    assert not hasattr(market, "orchestrator")
    assert not hasattr(position, "orchestrator")


def test_position_protection_fallback_is_not_a_trading_service_private_rule():
    policy = PositionProtectionFallbackPolicy()

    assert callable(policy.protection_from_decision)
    assert not hasattr(TradingService, "fallback_position_protection_from_decision")
    assert not hasattr(TradingService, "_fallback_position_protection_from_decision")


def test_position_profit_peak_state_is_not_a_trading_service_private_rule(tmp_path):
    tracker = PositionProfitPeakTracker(path=tmp_path / "peaks.json")

    assert callable(tracker.update)
    assert not hasattr(TradingService, "_position_peak_key")
    assert not hasattr(TradingService, "_load_position_profit_peaks")
    assert not hasattr(TradingService, "_save_position_profit_peaks")
    assert not hasattr(TradingService, "_update_position_profit_peak")
    assert not hasattr(TradingService, "_prune_position_profit_peaks")


def test_position_snapshot_syncer_is_not_a_trading_service_private_rule():
    syncer = PositionSnapshotSyncer()

    assert callable(syncer.sync)
    assert not hasattr(TradingService, "sync_local_open_position_snapshot")
    assert not hasattr(TradingService, "_sync_local_open_position_snapshot")


def test_opposite_entry_has_no_private_full_close_conversion():
    assert not hasattr(TradingService, "_normalize_review_decision_for_positions")


def test_exchange_position_state_is_not_a_trading_service_private_rule():
    state = ExchangePositionStatePolicy()
    provider = ExchangeProtectionMapProvider(
        symbol_normalizer=lambda symbol: str(symbol or ""),
        position_open_checker=state.is_open,
    )

    assert callable(state.is_open)
    assert callable(provider.fetch)
    assert not hasattr(TradingService, "exchange_position_is_open")
    assert not hasattr(TradingService, "_exchange_position_is_open")
    assert not hasattr(TradingService, "fetch_exchange_protection_map")
    assert not hasattr(TradingService, "_fetch_exchange_protection_map")


def test_exchange_close_fill_finder_is_not_a_trading_service_private_rule():
    finder = ExchangeCloseFillFinder(paper_okx_provider=lambda: None)

    assert callable(finder.find)
    assert not hasattr(TradingService, "find_exchange_close_fill")
    assert not hasattr(TradingService, "_find_exchange_close_fill")
    assert not hasattr(TradingService, "_order_fee_cost")


def test_entry_fee_provider_is_not_a_trading_service_private_rule():
    provider = EntryFeeProvider()

    assert callable(provider.entry_fee_for_position)
    assert callable(provider.proportional_fee)
    assert not hasattr(TradingService, "entry_fee_for_position")
    assert not hasattr(TradingService, "_entry_fee_for_position")
    assert not hasattr(TradingService, "_proportional_fee")


def test_position_time_parser_is_not_a_trading_service_private_rule():
    parser = PositionTimeParser()

    assert callable(parser.datetime_from_ms)
    assert callable(parser.position_age_minutes)
    assert not hasattr(TradingService, "datetime_from_ms")
    assert not hasattr(TradingService, "_datetime_from_ms")
    assert not hasattr(TradingService, "position_age_minutes")
    assert not hasattr(TradingService, "_position_age_minutes")


def test_memory_position_store_is_not_a_trading_service_private_rule():
    store = MemoryPositionStore(
        paper_executor_provider=lambda: None,
        symbol_normalizer=lambda symbol: str(symbol or ""),
    )

    assert callable(store.remove_open_position)
    assert not hasattr(TradingService, "remove_memory_position")
    assert not hasattr(TradingService, "_remove_memory_position")


def test_expert_memory_service_is_not_a_trading_service_private_rule():
    service = ExpertMemoryService(memory_enabled_provider=lambda: False)

    assert callable(service.context)
    assert callable(service.record_trade_reflection_in_session)
    assert callable(service.backfill_trade_reflections)
    assert not hasattr(TradingService, "_expert_memory_context")
    assert not hasattr(TradingService, "_realized_expert_weight_adjustments")
    assert not hasattr(TradingService, "_record_trade_reflection_in_session")
    assert not hasattr(TradingService, "_backfill_trade_reflections")
    assert not hasattr(TradingService, "_build_expert_lessons")


def test_account_accounting_service_is_not_a_trading_service_private_rule():
    async def balance_snapshot(_mode):
        return {"free": 123.0}

    async def allocation_state(_mode):
        return {"allocated": 456.0}

    service = AccountAccountingService(
        balance_snapshot_provider=balance_snapshot,
        allocation_state_provider=allocation_state,
        model_execution_mode_provider=lambda _model_name: "paper",
    )

    assert callable(service.allocated_order_balance)
    assert callable(service.persist_account_update)
    assert callable(service.record_unrealized_pnl)
    assert not hasattr(TradingService, "_allocated_order_balance")
    assert not hasattr(TradingService, "_get_account_balance")
    assert not hasattr(TradingService, "_get_account_equity_for_risk")
    assert not hasattr(TradingService, "_persist_account_update")
    assert not hasattr(TradingService, "_persist_paper_balance_delta")
    assert not hasattr(TradingService, "_persist_paper_execution_balance")
    assert not hasattr(TradingService, "_okx_tradeable_balance_from_snapshot")
    assert not hasattr(TradingService, "_okx_allocatable_balance_from_snapshot")


def test_execution_allocation_service_is_not_a_trading_service_private_rule():
    service = ExecutionAllocationService(
        balance_snapshot_provider=lambda _mode: None,
        active_executor_provider=lambda _mode: None,
        exchange_position_open_checker=lambda _payload: True,
        symbol_normalizer=lambda symbol: str(symbol or ""),
    )

    assert callable(service.calculate)
    assert not hasattr(TradingService, "_execution_allocation_state")


def test_exchange_backed_position_provider_is_not_a_trading_service_private_rule():
    provider = ExchangeBackedPositionProvider()

    assert callable(provider.ids)
    assert not hasattr(TradingService, "exchange_backed_position_ids")
    assert not hasattr(TradingService, "_exchange_backed_position_ids")


def test_position_margin_calculator_is_not_a_trading_service_private_rule():
    calculator = PositionMarginCalculator()

    assert callable(calculator.margin)
    assert not hasattr(TradingService, "position_margin")
    assert not hasattr(TradingService, "_position_margin")


def test_entry_market_data_quality_is_not_a_trading_service_private_rule():
    policy = EntryMarketDataQualityPolicy()
    reader = MarketValueReader()

    assert callable(policy.reason)
    assert callable(reader.read)
    assert not hasattr(TradingService, "market_value")
    assert not hasattr(TradingService, "_market_value")
    assert not hasattr(TradingService, "entry_market_data_quality_reason")
    assert not hasattr(TradingService, "_entry_market_data_quality_reason")


@pytest.mark.asyncio
async def test_okx_authoritative_sync_warning_pauses_execution_only() -> None:
    service = TradingService.__new__(TradingService)
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(is_open=False, get_state=lambda: {}),
    )
    service._okx_authoritative_sync_status_payload = lambda _now=None: {
        "status": "warning",
        "last_error": "OKX timeout",
        "last_requires_attention_count": 0,
    }

    reason = await service._new_pair_analysis_pause_reason("ensemble_trader", open_positions=[])

    assert "OKX 自动对账异常" in reason
    assert "OKX timeout" in reason
    assert (
        service._market_analysis_pause_reason(
            reason,
            run_market_analysis=True,
        )
        is None
    )


@pytest.mark.asyncio
async def test_okx_authoritative_sync_timeout_is_advisory_for_market_scan_after_success() -> None:
    service = TradingService.__new__(TradingService)
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(is_open=False, get_state=lambda: {}),
    )
    service._okx_authoritative_sync_status_payload = lambda _now=None: {
        "status": "degraded",
        "last_error": "OKX timeout",
        "last_requires_attention_count": 0,
        "last_success_at": "2026-09-29T06:00:00+00:00",
        "fresh_success_available": True,
    }
    service._get_model_execution_mode = lambda _model_name: "paper"
    service._okx_credential_presence = lambda _mode: {
        "configured": True,
        "missing_fields": [],
    }

    reason = await service._new_pair_analysis_pause_reason(
        "ensemble_trader",
        open_positions=[],
        allow_background_refresh=True,
    )

    assert reason is None


@pytest.mark.asyncio
async def test_okx_authoritative_sync_failure_keeps_market_observation_running() -> None:
    service = TradingService.__new__(TradingService)
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(is_open=False, get_state=lambda: {}),
    )
    service._okx_authoritative_sync_status_payload = lambda _now=None: {
        "status": "warning",
        "last_error": "private service circuit open",
        "last_requires_attention_count": 0,
        "fresh_success_available": False,
    }
    service._get_model_execution_mode = lambda _model_name: "paper"
    service._okx_credential_presence = lambda _mode: {
        "configured": True,
        "missing_fields": [],
    }

    reason = await service._new_pair_analysis_pause_reason(
        "ensemble_trader",
        open_positions=[],
        allow_background_refresh=True,
    )

    assert "OKX 自动对账异常" in str(reason)
    assert (
        service._market_analysis_pause_reason(
            reason,
            run_market_analysis=True,
        )
        is None
    )
    assert (
        service._market_analysis_pause_reason(
            reason,
            run_market_analysis=False,
        )
        == reason
    )


@pytest.mark.asyncio
async def test_okx_authoritative_sync_attention_pauses_new_pair_analysis() -> None:
    service = TradingService.__new__(TradingService)
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(is_open=False, get_state=lambda: {}),
    )
    service._okx_authoritative_sync_status_payload = lambda _now=None: {
        "status": "ok",
        "last_error": None,
        "last_requires_attention_count": 2,
    }

    reason = await service._new_pair_analysis_pause_reason("ensemble_trader", open_positions=[])

    assert "发现 2 个当前状态差异" in reason
    assert "暂停新开仓" in reason


@pytest.mark.asyncio
async def test_pending_okx_sync_pauses_new_pair_analysis() -> None:
    service = TradingService.__new__(TradingService)
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(is_open=False, get_state=lambda: {}),
    )
    service._okx_authoritative_sync_status_payload = lambda _now=None: {
        "status": "pending",
        "last_error": None,
        "last_requires_attention_count": 0,
    }

    reason = await service._new_pair_analysis_pause_reason(
        "ensemble_trader",
        open_positions=[],
    )

    assert reason == (
        "OKX 自动对账尚未完成首次成功同步；暂停新开仓，等待 OKX 与本地后台状态恢复一致。"
    )


@pytest.mark.asyncio
async def test_production_trade_gate_does_not_promote_model_from_live_mode_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trading_service.settings, "okx_live_api_key", "key")
    monkeypatch.setattr(trading_service.settings, "okx_live_api_secret", "secret")
    monkeypatch.setattr(trading_service.settings, "okx_live_passphrase", "pass")
    service = TradingService.__new__(TradingService)
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(
            is_open=False,
            get_state=lambda: {"daily_pnl": 0.0},
        ),
    )
    service._okx_authoritative_sync_entry_block_reason = lambda: None
    service._okx_authoritative_sync_status_payload = lambda: {"status": "ok"}
    service.ml_signal_service = SimpleNamespace(
        status=lambda: {
            "available": True,
            "live_ml_ready": False,
            "artifact_activation_manifest": {
                "live_ml_ready": False,
            },
            "metrics": {},
        }
    )
    decision = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.LONG,
        confidence=0.8,
        reasoning="test",
        raw_response={
            "authoritative_return_candidate": {
                "side_evidence": {
                    "expected_net_return_pct": 1.0,
                    "return_lcb_pct": 0.5,
                    "production_source_count": 100,
                    "profit_factor": 3.0,
                }
            },
            "live_ml_profit_contract": {"eligible": True},
        },
    )

    gate = await service.production_trade_gate_snapshot(
        decision,
        "ensemble_trader",
        "live",
        open_positions=[],
    )

    assert gate["mode"] == "live_rules_canary"
    assert gate["decision_authority"] == "rules"
    assert gate["model_can_influence"] is False
    assert (
        gate["evidence"]["training"]["current_decision_return_evidence"]["expected_net_return_pct"]
        == 1.0
    )


@pytest.mark.asyncio
async def test_production_trade_gate_uses_configured_live_canary_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trading_service.settings, "okx_live_api_key", "key")
    monkeypatch.setattr(trading_service.settings, "okx_live_api_secret", "secret")
    monkeypatch.setattr(trading_service.settings, "okx_live_passphrase", "pass")
    monkeypatch.setattr(trading_service.settings, "live_rules_canary_enabled", True)
    monkeypatch.setattr(
        trading_service.settings, "live_rules_canary_max_notional_usdt", 250.0
    )
    monkeypatch.setattr(
        trading_service.settings, "live_rules_canary_max_open_positions", 4
    )
    monkeypatch.setattr(
        trading_service.settings, "live_rules_canary_max_daily_loss_usdt", 75.0
    )
    service = TradingService.__new__(TradingService)
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(
            is_open=False,
            get_state=lambda: {"daily_pnl": 0.0},
        ),
    )
    service._okx_authoritative_sync_entry_block_reason = lambda: None
    service._okx_authoritative_sync_status_payload = lambda: {"status": "ok"}
    service.ml_signal_service = SimpleNamespace(
        status=lambda: {
            "available": True,
            "live_ml_ready": False,
            "artifact_activation_manifest": {"live_ml_ready": False},
            "metrics": {},
        }
    )
    decision = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.LONG,
        confidence=0.8,
        reasoning="configured live canary",
        raw_response={},
    )

    gate = await service.production_trade_gate_snapshot(
        decision,
        "ensemble_trader",
        "live",
        open_positions=[],
    )

    assert gate["mode"] == "live_rules_canary"
    assert gate["risk"] == {
        "max_notional_usdt": 250.0,
        "max_open_positions": 4,
        "max_daily_loss_usdt": 75.0,
    }


@pytest.mark.asyncio
async def test_production_trade_gate_uses_profit_authorized_ml_status_for_live_ml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trading_service.settings, "okx_live_api_key", "key")
    monkeypatch.setattr(trading_service.settings, "okx_live_api_secret", "secret")
    monkeypatch.setattr(trading_service.settings, "okx_live_passphrase", "pass")
    service = TradingService.__new__(TradingService)
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(
            is_open=False,
            get_state=lambda: {"daily_pnl": 0.0},
        ),
    )
    service._okx_authoritative_sync_entry_block_reason = lambda: None
    service._okx_authoritative_sync_status_payload = lambda: {"status": "ok"}
    service.ml_signal_service = SimpleNamespace(
        status=lambda: {
            "available": True,
            "live_ml_ready": True,
            "artifact_activation_manifest": {
                "activation_stage": "active",
                "live_ml_ready": True,
            },
            "metrics": {
                "sample_count": 50,
                PROFIT_TRAINING_TARGET: 0.2,
                "return_lcb_pct": 0.05,
                "profit_factor": 1.4,
            },
        }
    )
    decision = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.LONG,
        confidence=0.8,
        reasoning="test",
        raw_response={},
    )

    gate = await service.production_trade_gate_snapshot(
        decision,
        "ensemble_trader",
        "live",
        open_positions=[],
    )

    assert gate["mode"] == "live_ml"
    assert gate["decision_authority"] == "model"
    assert gate["model_can_influence"] is True


@pytest.mark.asyncio
async def test_live_credentials_missing_pauses_new_market_analysis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trading_service.settings, "okx_live_api_key", "")
    monkeypatch.setattr(trading_service.settings, "okx_live_api_secret", "")
    monkeypatch.setattr(trading_service.settings, "okx_live_passphrase", "")
    service = TradingService.__new__(TradingService)
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(is_open=False, get_state=lambda: {}),
    )
    service._okx_authoritative_sync_entry_block_reason = lambda: None
    service._get_model_execution_mode = lambda _model_name: "live"

    reason = await service._new_pair_analysis_pause_reason(
        "ensemble_trader",
        open_positions=[],
    )

    assert reason == (
        "实盘 OKX 凭据未配置完整，暂停新市场分析和新开仓。"
        "缺少字段：api_key, api_secret, passphrase。"
    )


@pytest.mark.asyncio
async def test_local_ai_tools_auto_train_blocks_when_okx_daily_training_gate_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    calls: list[str] = []

    class FakeLocalAITools:
        def enabled(self) -> bool:
            return True

        async def status(self) -> dict[str, Any]:
            calls.append("status")
            return {"available": True}

        async def train(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            calls.append("train")
            return {"trained": True}

    monkeypatch.setattr(
        "services.okx_training_gate.okx_training_refresh_gate",
        lambda: {
            "allowed": False,
            "reason": "okx_daily_reconciliation_training_blocked",
            "can_refresh_training": False,
            "read_only": True,
            "mutates_database": False,
        },
    )
    service.local_ai_tools = FakeLocalAITools()

    result = await service.train_local_ai_tools(force=True)

    assert result["trained"] is False
    assert result["reason"] == "okx_daily_reconciliation_training_blocked"
    assert result["okx_daily_reconciliation_gate"]["allowed"] is False
    assert calls == []


@pytest.mark.asyncio
async def test_local_ml_auto_train_process_isolated_from_trading_database_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    captured: dict[str, Any] = {}

    class FakeProcess:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return (
                b'{"event":"refusing incompatible ML signal artifact"}\n'
                b"BB_LOCAL_ML_AUTO_TRAIN_RESULT_JSON="
                b'{"trained":false,"reason":"not_due"}\n',
                b"",
            )

    async def fake_create_subprocess_exec(*args: str, **kwargs: Any) -> FakeProcess:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(
        trading_service.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    result = await service._run_local_ml_training_subprocess()

    assert result["reason"] == "not_due"
    assert result["training_process_isolated"] is True
    script_path = next(
        str(argument).replace("\\", "/")
        for argument in captured["args"]
        if str(argument).replace("\\", "/").endswith(
            "scripts/run_local_ml_auto_train.py"
        )
    )
    assert script_path.endswith("scripts/run_local_ml_auto_train.py")
    assert captured["kwargs"]["cwd"] == str(trading_service.PROJECT_ROOT)


@pytest.mark.asyncio
async def test_okx_order_fact_account_discovery_isolated_from_trading_database_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    captured: dict[str, Any] = {}

    class FakeProcess:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return (
                b'{"event":"account order facts synchronized"}\n'
                b"BB_OKX_ORDER_FACT_SYNC_RESULT_JSON="
                b'{"status":"ok","okx_pull_available":true,"confirmed_count":12}\n',
                b"",
            )

    async def fake_create_subprocess_exec(*args: str, **kwargs: Any) -> FakeProcess:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(
        trading_service.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    result = await service._run_okx_order_fact_sync_subprocess(
        mode="paper",
        lookback_hours=24,
        limit=100,
        timeout_seconds=120.0,
    )

    assert result["status"] == "ok"
    assert result["confirmed_count"] == 12
    assert result["process_isolated"] is True
    script_path = str(captured["args"][1]).replace("\\", "/")
    assert script_path.endswith("scripts/run_okx_order_fact_sync.py")
    assert captured["args"][2:] == (
        "--mode",
        "paper",
        "--lookback-hours",
        "24",
        "--limit",
        "100",
        "--timeout-seconds",
        "120.0",
    )
    assert captured["kwargs"]["cwd"] == str(trading_service.PROJECT_ROOT)


@pytest.mark.asyncio
async def test_okx_order_fact_isolated_process_start_failure_is_deferred(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)

    async def fail_create_subprocess_exec(*_args: str, **_kwargs: Any) -> None:
        raise OSError("process creation unavailable")

    monkeypatch.setattr(
        trading_service.asyncio,
        "create_subprocess_exec",
        fail_create_subprocess_exec,
    )

    result = await service._run_okx_order_fact_sync_subprocess(
        mode="paper",
        lookback_hours=24,
        limit=100,
        timeout_seconds=120.0,
    )

    assert result["status"] == "deferred"
    assert result["okx_pull_available"] is False
    assert result["deferred_stages"] == ["isolated_process"]
    assert result["process_isolated"] is True
    assert result["error"] == "process creation unavailable"


@pytest.mark.asyncio
async def test_local_ml_auto_train_requires_framed_machine_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    failures: list[dict[str, Any]] = []
    service._record_training_subprocess_failure = (  # type: ignore[method-assign]
        lambda **payload: failures.append(payload)
    )

    class FakeProcess:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b'{"trained":false,"reason":"not_due"}', b""

    async def fake_create_subprocess_exec(*_args: str, **_kwargs: Any) -> FakeProcess:
        return FakeProcess()

    monkeypatch.setattr(
        trading_service.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    result = await service._run_local_ml_training_subprocess()

    assert result["trained"] is False
    assert result["reason"] == "error"
    assert result["error"] == "local ML auto-train result frame missing"
    assert failures == [
        {
            "scheduler_id": "local_ml_auto_train",
            "model_ids": ("local_ml_profit_quality",),
            "error": "local ML auto-train result frame missing",
        }
    ]


def test_dead_training_subprocess_closes_state_and_reclaims_lease() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[tuple[str, dict[str, Any]]] = []
    released: list[bool] = []

    class FakeLease:
        def release(self) -> None:
            released.append(True)

    class FakeStore:
        def read(self) -> dict[str, Any]:
            return {
                "models": {
                    "local_ml_profit_quality": {
                        "state": "running",
                        "active_run_id": "run-1",
                    }
                }
            }

        def record_exception(self, **kwargs: Any) -> None:
            calls.append(("record_exception", kwargs))

        def try_acquire_lease(self, **kwargs: Any) -> SimpleNamespace:
            calls.append(("try_acquire_lease", kwargs))
            return SimpleNamespace(acquired=True, lease=FakeLease())

    service.model_training_state_store = FakeStore()

    service._record_training_subprocess_failure(
        scheduler_id="local_ml_auto_train",
        model_ids=("local_ml_profit_quality",),
        error="worker exited without result",
    )

    assert calls[0][0] == "record_exception"
    assert calls[0][1]["run_id"] == "run-1"
    assert calls[0][1]["error"] == "worker exited without result"
    assert calls[1] == (
        "try_acquire_lease",
        {
            "scheduler_id": "local_ml_auto_train",
            "stale_after_seconds": model_training_coordinator.AUTO_TRAIN_LEASE_STALE_SECONDS,
        },
    )
    assert released == [True]


def test_timed_out_training_subprocess_reclaims_lease() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[tuple[str, dict[str, Any]]] = []
    released: list[bool] = []

    class FakeLease:
        def release(self) -> None:
            released.append(True)

    class FakeStore:
        def read(self) -> dict[str, Any]:
            return {
                "models": {
                    "local_ml_profit_quality": {
                        "state": "running",
                        "active_run_id": "run-timeout",
                    }
                }
            }

        def record_timeout(self, **kwargs: Any) -> None:
            calls.append(("record_timeout", kwargs))

        def try_acquire_lease(self, **kwargs: Any) -> SimpleNamespace:
            calls.append(("try_acquire_lease", kwargs))
            return SimpleNamespace(acquired=True, lease=FakeLease())

    service.model_training_state_store = FakeStore()

    service._record_training_subprocess_timeout(
        scheduler_id="local_ml_auto_train",
        model_ids=("local_ml_profit_quality",),
        error="worker timed out",
    )

    assert calls[0][0] == "record_timeout"
    assert calls[0][1]["run_id"] == "run-timeout"
    assert calls[1][0] == "try_acquire_lease"
    assert released == [True]


@pytest.mark.asyncio
async def test_local_ai_tools_training_uses_framed_result_after_stdout_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    captured: dict[str, Any] = {}

    class FakeProcess:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return (
                b'{"event":"paper observation refreshed"}\n'
                b"BB_LOCAL_AI_TOOLS_TRAIN_RESULT_JSON="
                b'{"trained":true,"model_count":6}\n',
                b"",
            )

    async def fake_create_subprocess_exec(*args: str, **kwargs: Any) -> FakeProcess:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(
        trading_service.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    result = await service._run_local_ai_tools_training_subprocess()

    assert result == {"trained": True, "model_count": 6}
    command = captured["args"]
    assert command[command.index("--training-mode") + 1] == "walk_forward"
    assert "--persist-artifact" in command
    assert "--confirm-phase3-rebuild" in command
    assert "--model-stage" not in command
    assert captured["kwargs"]["env"]["BB_TRAINING_MAX_WORKERS"] == "1"
    assert not service._training_process_set()


@pytest.mark.asyncio
async def test_local_ai_tools_training_preserves_structured_failure_on_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)

    class FakeProcess:
        returncode = 2

        async def communicate(self) -> tuple[bytes, bytes]:
            return (
                b"BB_LOCAL_AI_TOOLS_TRAIN_RESULT_JSON="
                b'{"trained":false,"reason":"resource_error","error":"MemoryError"}\n',
                b"traceback tail",
            )

    async def fake_create_subprocess_exec(*_args: str, **_kwargs: Any) -> FakeProcess:
        return FakeProcess()

    monkeypatch.setattr(
        trading_service.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    result = await service._run_local_ai_tools_training_subprocess()

    assert result == {
        "trained": False,
        "reason": "resource_error",
        "error": "MemoryError",
    }


@pytest.mark.asyncio
async def test_local_ai_tools_training_requires_framed_machine_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)

    class FakeProcess:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b'{"trained":true,"model_count":6}', b""

    async def fake_create_subprocess_exec(*_args: str, **_kwargs: Any) -> FakeProcess:
        return FakeProcess()

    monkeypatch.setattr(
        trading_service.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    result = await service._run_local_ai_tools_training_subprocess()

    assert result["trained"] is False
    assert result["reason"] == "invalid_training_response"
    assert result["error"] == "local AI tools training result frame missing"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_shared_local_tools_worker_reaps_child_on_timeout_or_cancellation(
    monkeypatch: pytest.MonkeyPatch, cancelled: bool,
) -> None:
    from services import model_training_coordinator as coordinator

    started = asyncio.Event()
    tracked: set[Any] = set()

    class FakeProcess:
        returncode = None
        killed = False
        waited = False

        async def communicate(self):
            started.set()
            await asyncio.Event().wait()

        def kill(self):
            self.killed = True

        async def wait(self):
            self.waited = True
            self.returncode = -9

    process = FakeProcess()

    async def create(*_args, **_kwargs):
        return process

    monkeypatch.setattr(coordinator.asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(coordinator, "AUTO_TRAIN_LEASE_STALE_SECONDS", 0.01)
    task = asyncio.create_task(coordinator.run_local_ai_tools_training_worker(tracked))
    await started.wait()
    if cancelled:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        result = await task
        assert result["trained"] is False
        assert result["reason"] == "timeout"
    assert process.killed and process.waited
    assert not tracked


@pytest.mark.asyncio
async def test_local_ai_cursor_probe_isolated_from_trading_database_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    captured: dict[str, Any] = {}

    class FakeProcess:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return (
                b'{"reason":"cursor_probe_complete",'
                b'"completed_shadow_sample_count":14,'
                b'"completed_trade_sample_count":61}',
                b"",
            )

    async def fake_create_subprocess_exec(*args: str, **kwargs: Any) -> FakeProcess:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(
        trading_service.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )
    original_low_priority_command = model_training_coordinator.low_priority_training_command
    monkeypatch.setattr(
        model_training_coordinator,
        "low_priority_training_command",
        lambda command: original_low_priority_command(
            command,
            platform_name="posix",
            nice_path="/usr/bin/nice",
        ),
    )
    original_wait_for = model_training_coordinator.asyncio.wait_for

    async def capture_wait_for(awaitable, **kwargs):
        captured["timeout"] = kwargs["timeout"]
        return await original_wait_for(awaitable, **kwargs)

    monkeypatch.setattr(
        model_training_coordinator.asyncio,
        "wait_for",
        capture_wait_for,
    )

    result = await service._run_local_ai_tools_training_cursor_subprocess()

    assert result["reason"] == "cursor_probe_complete"
    assert result["completed_shadow_sample_count"] == 14
    assert result["completed_trade_sample_count"] == 61
    assert result["training_process_isolated"] is True
    assert captured["args"][:3] == ("/usr/bin/nice", "-n", "10")
    script_path = next(
        str(arg).replace("\\", "/")
        for arg in captured["args"]
        if "run_local_ai_tools_training_cursors.py" in str(arg)
    )
    assert script_path.endswith("scripts/run_local_ai_tools_training_cursors.py")
    assert captured["kwargs"]["cwd"] == str(trading_service.PROJECT_ROOT)
    assert captured["timeout"] == model_training_coordinator.LOCAL_AI_TOOLS_CURSOR_PROBE_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    ("method_name", "kwargs", "stdout", "expected_error"),
    (
        (
            "_run_okx_order_fact_sync_subprocess",
            {
                "mode": "paper",
                "lookback_hours": 24,
                "limit": 100,
                "timeout_seconds": 120.0,
            },
            (
                b"BB_OKX_ORDER_FACT_SYNC_RESULT_JSON="
                b'{"status":"ok","okx_pull_available":true}\n'
            ),
            "isolated OKX order fact sync exited with code 17 without stderr",
        ),
        (
            "_run_local_ml_training_subprocess",
            {},
            (
                b"BB_LOCAL_ML_AUTO_TRAIN_RESULT_JSON="
                b'{"trained":false,"reason":"not_due"}\n'
            ),
            "isolated local ML training exited with code 17 without stderr",
        ),
        (
            "_run_local_ai_tools_training_subprocess",
            {},
            b"",
            "isolated local AI tools training exited with code 17 without stderr",
        ),
        (
            "_run_local_ai_tools_training_cursor_subprocess",
            {},
            b"",
            "isolated Local AI cursor probe exited with code 17 without stderr",
        ),
    ),
)
@pytest.mark.asyncio
async def test_isolated_subprocess_empty_stderr_reports_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    method_name: str,
    kwargs: dict[str, Any],
    stdout: bytes,
    expected_error: str,
) -> None:
    service = TradingService.__new__(TradingService)
    failures: list[dict[str, Any]] = []
    if method_name == "_run_local_ml_training_subprocess":
        service._record_training_subprocess_failure = (  # type: ignore[method-assign]
            lambda **payload: failures.append(payload)
        )

    class FakeProcess:
        returncode = 17

        async def communicate(self) -> tuple[bytes, bytes]:
            return stdout, b""

    async def fake_create_subprocess_exec(*_args: str, **_kwargs: Any) -> FakeProcess:
        return FakeProcess()

    monkeypatch.setattr(
        trading_service.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    result = await getattr(service, method_name)(**kwargs)

    assert result["error"] == expected_error
    assert result["error"] != "str"
    if method_name == "_run_local_ml_training_subprocess":
        assert failures and failures[0]["error"] == expected_error


@pytest.mark.asyncio
async def test_local_ml_auto_train_failure_uses_retry_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    delays: list[float] = []
    service._run_local_ml_training_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {
            "trained": False,
            "reason": "error",
            "error": "QueuePool connection timed out",
            "training_process_isolated": True,
        }
    )
    service.train_local_ai_tools = lambda: _async_value(  # type: ignore[method-assign]
        {"trained": False, "reason": "not_due"}
    )

    async def stop_after_sleep(delay: float) -> None:
        delays.append(delay)
        service._running = False

    monkeypatch.setattr(trading_service.asyncio, "sleep", stop_after_sleep)

    await service._ml_auto_train_loop()

    assert delays == [trading_service.AUTO_TRAIN_FAILURE_BACKOFF_MIN_SECONDS]


@pytest.mark.asyncio
async def test_auto_train_failure_backoff_grows_and_caps() -> None:
    service = TradingService.__new__(TradingService)
    failure = {"reason": "error"}

    assert service._auto_train_failure_delay([failure]) == 30 * 60
    assert service._auto_train_failure_delay([failure]) == 60 * 60
    assert service._auto_train_failure_delay([failure]) == 2 * 60 * 60
    for _ in range(8):
        delay = service._auto_train_failure_delay([failure])
    assert delay == 4 * 60 * 60


@pytest.mark.asyncio
async def test_local_ml_immature_partition_is_info_and_uses_normal_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    delays: list[float] = []
    logs: list[tuple[str, str, dict[str, Any]]] = []
    service._run_local_ml_training_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {
            "trained": False,
            "reason": "decision_group_training_partition_immature",
            "train_sample_count": 5,
            "train_decision_group_count": 5,
            "purged_training_sample_count": 37,
        }
    )
    service.train_local_ai_tools = lambda: _async_value(  # type: ignore[method-assign]
        {"trained": False, "reason": "not_due"}
    )

    async def stop_after_sleep(delay: float) -> None:
        delays.append(delay)
        service._running = False

    logger = SimpleNamespace(
        info=lambda event, **kwargs: logs.append(("info", event, kwargs)),
        warning=lambda event, **kwargs: logs.append(("warning", event, kwargs)),
    )
    monkeypatch.setattr(model_training_coordinator, "logger", logger)
    monkeypatch.setattr(trading_service.asyncio, "sleep", stop_after_sleep)

    await service._ml_auto_train_loop()

    assert delays == [model_training_coordinator.AUTO_TRAIN_CHECK_INTERVAL_SECONDS]
    assert [level for level, _event, _kwargs in logs] == ["info"]
    assert logs[0][1] == "local ML signal auto-train waiting for mature data"
    assert logs[0][2]["purged_training_sample_count"] == 37


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["error", "invalid_training_response"])
async def test_local_ai_training_failure_uses_retry_interval(
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    delays: list[float] = []
    service._run_local_ml_training_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {"trained": False, "reason": "not_due"}
    )
    service.train_local_ai_tools = lambda: _async_value(  # type: ignore[method-assign]
        {
            "trained": False,
            "reason": reason,
            "error": "QueuePool connection timed out in isolated cursor probe",
            "training_process_isolated": True,
        }
    )

    async def stop_after_sleep(delay: float) -> None:
        delays.append(delay)
        service._running = False

    monkeypatch.setattr(trading_service.asyncio, "sleep", stop_after_sleep)

    await service._ml_auto_train_loop()

    assert delays == [trading_service.AUTO_TRAIN_FAILURE_BACKOFF_MIN_SECONDS]


@pytest.mark.asyncio
async def test_local_ai_training_runs_after_long_ml_run_to_avoid_resource_contention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._start_time = datetime.now(UTC) - timedelta(minutes=5)
    order: list[str] = []

    async def slow_ml() -> dict[str, Any]:
        order.append("ml_start")
        order.append("ml_done")
        return {"trained": False, "reason": "not_due"}

    async def local_ai() -> dict[str, Any]:
        order.append("local_ai")
        return {"trained": False, "reason": "not_due"}

    service._run_local_ml_training_subprocess = slow_ml  # type: ignore[method-assign]
    service.train_local_ai_tools = local_ai  # type: ignore[method-assign]

    async def stop_after_sleep(_delay: float) -> None:
        service._running = False

    monkeypatch.setattr(trading_service.asyncio, "sleep", stop_after_sleep)

    await service._ml_auto_train_loop()

    assert order == ["ml_start", "ml_done", "local_ai"]


@pytest.mark.asyncio
async def test_local_ai_tools_auto_train_persists_artifact_after_status_probe_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import train_local_ai_tools_models as train_script

    service = TradingService.__new__(TradingService)
    service._local_tools_last_completed_shadow_count = 0
    captured: dict[str, Any] = {}

    class FakeLocalAITools:
        def enabled(self) -> bool:
            return True

        async def status(self) -> dict[str, Any]:
            raise TimeoutError("phase3 status endpoint timed out")

        async def train(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            captured["args"] = args
            captured["kwargs"] = kwargs
            return {
                "trained": True,
                "shadow_sample_count": len(args[0]),
                "trade_sample_count": len(args[1]),
                "trained_at": "2026-06-30T08:00:00+00:00",
            }

    async def load_shadow_samples(_limit: int | None = None) -> list[dict[str, Any]]:
        assert _limit is None
        return [
            {"id": 1, "features": {"symbol": "BTC/USDT"}},
            {"id": 2, "features": {"symbol": "ETH/USDT"}},
        ]

    async def load_trade_samples(_limit: int | None = None) -> list[dict[str, Any]]:
        assert _limit is None
        return [{"id": 2, "symbol": "BTC/USDT", "side": "long", "pnl": 1.2}]

    async def load_empty(_limit: int | None = None) -> list[dict[str, Any]]:
        assert _limit is None
        return []

    async def completed_trade_count() -> int:
        return 33

    def annotate_payload(
        *,
        shadow_samples: list[dict[str, Any]],
        trade_samples: list[dict[str, Any]],
        sequence_samples: list[dict[str, Any]],
        text_sentiment_samples: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "shadow_samples": shadow_samples,
            "trade_samples": trade_samples,
            "sequence_samples": sequence_samples,
            "text_sentiment_samples": text_sentiment_samples,
            "quality_report": {
                "totals": {
                    "total": 2,
                    "excluded": 0,
                    "effective_weight_ratio": 1.0,
                }
            },
            "governance_report": {
                "trainable_sample_count": 2,
                "contamination_risk": "low",
            },
        }

    monkeypatch.setattr(
        "services.okx_training_gate.okx_training_refresh_gate",
        lambda: {
            "allowed": True,
            "reason": "okx_daily_reconciliation_allows_training_refresh",
            "can_refresh_training": True,
            "read_only": True,
            "mutates_database": False,
        },
    )
    monkeypatch.setattr(train_script, "_load_shadow_samples", load_shadow_samples)
    monkeypatch.setattr(train_script, "_load_trade_samples", load_trade_samples)
    monkeypatch.setattr(train_script, "_load_sequence_samples", load_empty)
    monkeypatch.setattr(train_script, "_load_text_sentiment_samples", load_empty)
    monkeypatch.setattr(train_script, "_completed_trade_sample_count", completed_trade_count)
    monkeypatch.setattr(
        "services.training_data_quality.annotate_training_payload",
        annotate_payload,
    )
    service.local_ai_tools = FakeLocalAITools()
    service._completed_shadow_backtest_total = lambda: _async_value(9999)  # type: ignore[method-assign]
    service._run_local_ai_tools_training_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {
            "trained": True,
            "shadow_sample_count": 2,
            "completed_shadow_sample_count": 9999,
            "completed_trade_sample_count": 33,
        }
    )

    result = await service.train_local_ai_tools(force=True)

    assert result["trained"] is True
    assert result["completed_shadow_sample_count"] == 9999
    assert result["completed_trade_sample_count"] == 33
    assert result["training_process_isolated"] is True
    assert result["training_policy"]["concurrency_policy"] == (
        "exclusive_local_ai_tools_training_process_lock"
    )
    assert result["training_policy"]["status_probe_fallback"] == ("train_in_isolated_process")
    assert captured == {}


@pytest.mark.asyncio
async def test_local_ai_tools_auto_train_checks_cursors_before_loading_training_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import train_local_ai_tools_models as train_script

    service = TradingService.__new__(TradingService)
    service._local_tools_last_completed_shadow_count = 0

    class FakeLocalAITools:
        def enabled(self) -> bool:
            return True

        async def status(self) -> dict[str, Any]:
            return {
                "available": True,
                "model_bundle_available": True,
                "last_trained_completed_shadow_sample_count": 10,
                "last_trained_completed_trade_sample_count": 3,
            }

    async def fail_heavy_load(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise AssertionError("not-due checks must not load the full training payload")

    monkeypatch.setattr(
        "services.okx_training_gate.okx_training_refresh_gate",
        lambda: {"allowed": True},
    )
    monkeypatch.setattr(
        train_script,
        "_completed_trade_sample_count",
        lambda: _async_value(3),
    )
    monkeypatch.setattr(train_script, "_load_sequence_samples", fail_heavy_load)
    service.local_ai_tools = FakeLocalAITools()
    service._run_local_ai_tools_training_cursor_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {
            "reason": "cursor_probe_complete",
            "completed_shadow_sample_count": 10,
            "completed_trade_sample_count": 3,
        }
    )

    result = await service._maybe_train_local_ai_tools_process(force=False)

    assert result["trained"] is False
    assert result["reason"] == "not_due"
    assert result["training_policy"]["process_boundary"] == ("dedicated_training_subprocess")


@pytest.mark.asyncio
async def test_local_ai_tools_auto_train_waits_for_independent_group_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import train_local_ai_tools_models as train_script

    service = TradingService.__new__(TradingService)
    service._local_tools_last_completed_shadow_count = 0
    service._local_tools_active_training_run_id = "isolated-training-run"
    started_runs: list[dict[str, Any]] = []

    class FakeTrainingState:
        def start_run(self, **kwargs: Any) -> None:
            started_runs.append(kwargs)

    class FakeLocalAITools:
        def enabled(self) -> bool:
            return True

        async def status(self) -> dict[str, Any]:
            return {
                "available": True,
                "model_bundle_available": True,
                "last_trained_completed_shadow_sample_count": 10,
                "last_trained_completed_trade_sample_count": 3,
                "last_trained_completed_training_decision_group_count": 155,
                "trained_at": datetime.now(UTC).isoformat(),
            }

    async def fail_heavy_load(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise AssertionError("due auto-training must not load payload in the trading process")

    monkeypatch.setattr(
        "services.okx_training_gate.okx_training_refresh_gate",
        lambda: {"allowed": True},
    )
    monkeypatch.setattr(
        train_script,
        "_completed_trade_sample_count",
        lambda: _async_value(3),
    )
    monkeypatch.setattr(train_script, "_load_sequence_samples", fail_heavy_load)
    service.local_ai_tools = FakeLocalAITools()
    service.model_training_state_store = FakeTrainingState()
    service._run_local_ai_tools_training_cursor_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {
            "reason": "cursor_probe_complete",
            "completed_shadow_sample_count": 11,
            "completed_trade_sample_count": 3,
            "completed_training_decision_group_count": 156,
            "training_distribution_profile": {"features": {}},
        }
    )
    service._run_local_ai_tools_training_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {
            "trained": True,
            "shadow_sample_count": 12,
            "completed_shadow_sample_count": 12,
            "last_trained_completed_shadow_sample_count": 12,
            "completed_trade_sample_count": 4,
            "last_trained_completed_trade_sample_count": 4,
        }
    )

    result = await service._maybe_train_local_ai_tools_process(force=False)

    assert result["trained"] is False
    assert result["reason"] == "not_due"
    assert result["training_process_isolated"] is True
    assert result["new_shadow_sample_count"] == 1
    assert result["new_decision_group_count"] == 1
    assert started_runs == []
    assert result["training_policy"]["process_boundary"] == ("dedicated_training_subprocess")


@pytest.mark.asyncio
async def test_local_ai_tools_uses_persisted_cumulative_cursors_for_not_due_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._local_tools_last_completed_shadow_count = 0

    class FakeTrainingState:
        def read(self) -> dict[str, Any]:
            return {
                "models": {
                    "local_ai_profit_prediction": {
                        "sample_cursor": {
                            "shadow": 74555,
                            "trade": 409,
                            "decision_group": 21918,
                        },
                        "last_finished_at": datetime.now(UTC).isoformat(),
                        "last_successful_training_at": (
                            datetime.now(UTC) - timedelta(hours=7)
                        ).isoformat(),
                        "history": [
                            {
                                "event": "interrupted",
                                "at": datetime.now(UTC).isoformat(),
                            }
                        ],
                    }
                }
            }

    class FakeLocalAITools:
        def enabled(self) -> bool:
            return True

        async def status(self) -> dict[str, Any]:
            return {
                "available": True,
                "model_bundle_available": True,
                "last_trained_completed_shadow_sample_count": 1397,
                "last_trained_completed_trade_sample_count": 64,
                "last_trained_completed_training_decision_group_count": 1397,
                "trained_at": (datetime.now(UTC) - timedelta(days=1)).isoformat(),
            }

    monkeypatch.setattr(
        "services.okx_training_gate.okx_training_refresh_gate",
        lambda: {"allowed": True},
    )
    service.local_ai_tools = FakeLocalAITools()
    service.model_training_state_store = FakeTrainingState()
    service._run_local_ai_tools_training_cursor_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {
            "reason": "cursor_probe_complete",
            "completed_shadow_sample_count": 75101,
            "completed_trade_sample_count": 409,
            "completed_training_decision_group_count": 22074,
            "training_distribution_profile": {"features": {}},
        }
    )

    async def forbidden_training() -> dict[str, Any]:
        raise AssertionError("156 new groups are below the scaled batch threshold")

    service._run_local_ai_tools_training_subprocess = forbidden_training  # type: ignore[method-assign]

    result = await service._maybe_train_local_ai_tools_process(force=False)

    assert result["reason"] == "not_due"
    assert result["last_trained_completed_shadow_sample_count"] == 74555
    assert result["new_shadow_sample_count"] == 546
    assert result["last_trained_completed_trade_sample_count"] == 409
    assert result["new_trade_sample_count"] == 0
    assert result["last_trained_completed_training_decision_group_count"] == 21918
    assert result["new_decision_group_count"] == 156
    assert result["training_policy"]["trigger_contract"][
        "seconds_since_last_successful_training"
    ] >= 7 * 60 * 60 - 5


@pytest.mark.asyncio
async def test_local_ai_tools_auto_train_cools_down_small_drift_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._local_tools_last_completed_shadow_count = 0

    class FakeTrainingState:
        def read(self) -> dict[str, Any]:
            return {"models": {}}

        def start_run(self, **_kwargs: Any) -> None:
            raise AssertionError("cooldown-protected drift must not start training")

    class FakeLocalAITools:
        def enabled(self) -> bool:
            return True

        async def status(self) -> dict[str, Any]:
            return {
                "available": True,
                "model_bundle_available": True,
                "last_trained_completed_shadow_sample_count": 20_016,
                "last_trained_completed_trade_sample_count": 295,
                "last_trained_completed_training_decision_group_count": 20_016,
                "trained_at": (datetime.now(UTC) - timedelta(hours=1)).isoformat(),
                "training_distribution_profile": {
                    "features": {"returns_5": {"mean": 0.0, "std": 0.1}}
                },
            }

    monkeypatch.setattr(
        "services.okx_training_gate.okx_training_refresh_gate",
        lambda: {"allowed": True},
    )
    service.local_ai_tools = FakeLocalAITools()
    service.model_training_state_store = FakeTrainingState()
    service._run_local_ai_tools_training_cursor_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {
            "reason": "cursor_probe_complete",
            "completed_shadow_sample_count": 20_049,
            "completed_trade_sample_count": 295,
            "completed_training_decision_group_count": 20_049,
            "training_distribution_profile": {
                "features": {"returns_5": {"mean": 1.0, "std": 0.1}}
            },
        }
    )

    async def forbidden_training() -> dict[str, Any]:
        raise AssertionError("small drift batches within cooldown must not retrain")

    service._run_local_ai_tools_training_subprocess = forbidden_training  # type: ignore[method-assign]

    result = await service._maybe_train_local_ai_tools_process(force=False)

    assert result["trained"] is False
    assert result["reason"] == "not_due"
    trigger = result["training_policy"]["trigger_contract"]
    assert trigger["distribution_drift"]["detected"] is True
    assert trigger["new_mature_decision_group_count"] == 33
    assert trigger["effective_batch_decision_group_threshold"] == 1001
    assert trigger["minimum_retraining_interval_elapsed"] is False


@pytest.mark.asyncio
async def test_rejected_training_profile_cannot_hide_deployed_model_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._local_tools_last_completed_shadow_count = 0
    at = (datetime.now(UTC) - timedelta(hours=7)).isoformat()
    deployed = {"features": {"returns_5": {"mean": 0.0, "std": 0.1}}}
    recent = {"features": {"returns_5": {"mean": 1.0, "std": 0.1}}}

    class FakeTrainingState:
        def read(self) -> dict[str, Any]:
            return {"models": {"local_ai_profit_prediction": {
                "sample_cursor": {"shadow": 20_016, "trade": 295, "decision_group": 20_016},
                "last_successful_training_at": at,
                "last_finished_at": at,
                "last_result": {
                    "challenger_rejected": True,
                    "completed_shadow_sample_count": 20_016,
                    "completed_trade_sample_count": 295,
                    "authoritative_trade_training_probe": {"fingerprint": "same"},
                    "training_distribution_profile": recent,
                },
            }}}

    class FakeLocalAITools:
        def enabled(self) -> bool:
            return True

        async def status(self) -> dict[str, Any]:
            return {
                "available": True,
                "model_bundle_available": True,
                "last_trained_completed_shadow_sample_count": 20_016,
                "last_trained_completed_trade_sample_count": 295,
                "last_trained_completed_training_decision_group_count": 20_016,
                "trained_at": at,
                "training_distribution_profile": deployed,
            }

    monkeypatch.setattr(
        "services.okx_training_gate.okx_training_refresh_gate", lambda: {"allowed": True},
    )
    service.local_ai_tools = FakeLocalAITools()
    service.model_training_state_store = FakeTrainingState()
    service._run_local_ai_tools_training_cursor_subprocess = lambda: _async_value({
        "reason": "cursor_probe_complete",
        "completed_shadow_sample_count": 20_049,
        "completed_trade_sample_count": 295,
        "completed_training_decision_group_count": 20_049,
        "training_distribution_profile": recent,
    })
    service._run_local_ai_tools_training_subprocess = lambda: _async_value({"trained": True})

    result = await service._maybe_train_local_ai_tools_process(force=False)

    trigger = result["training_policy"]["trigger_contract"]
    assert result["trained"] is True
    assert trigger["reason"] == "distribution_drift_with_new_labels"
    assert trigger["new_mature_decision_group_count"] == 33
    assert trigger["distribution_drift"]["maximum_shift"] == 10.0


@pytest.mark.asyncio
async def test_local_ai_tools_auto_train_rebuilds_when_clean_view_rebases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import train_local_ai_tools_models as train_script

    service = TradingService.__new__(TradingService)
    service._local_tools_last_completed_shadow_count = 0

    class FakeLocalAITools:
        def enabled(self) -> bool:
            return True

        async def status(self) -> dict[str, Any]:
            return {
                "available": True,
                "model_bundle_available": True,
                "last_trained_completed_shadow_sample_count": 11,
                "last_trained_completed_trade_sample_count": 3,
                "last_trained_completed_training_decision_group_count": 11,
            }

    monkeypatch.setattr(
        "services.okx_training_gate.okx_training_refresh_gate",
        lambda: {"allowed": True},
    )
    monkeypatch.setattr(
        train_script,
        "_completed_trade_sample_count",
        lambda: _async_value(3),
    )
    service.local_ai_tools = FakeLocalAITools()
    service._run_local_ai_tools_training_cursor_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {
            "reason": "cursor_probe_complete",
            "completed_shadow_sample_count": 10,
            "completed_trade_sample_count": 3,
            "completed_training_decision_group_count": 10,
            "training_distribution_profile": {"features": {}},
        }
    )
    service._run_local_ai_tools_training_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {"trained": True, "shadow_sample_count": 4}
    )

    result = await service._maybe_train_local_ai_tools_process(force=False)

    assert result["trained"] is True
    assert result["new_shadow_sample_count"] == 0
    assert result["training_process_isolated"] is True
    assert result["last_trained_completed_shadow_sample_count"] == 10
    assert result["last_trained_completed_trade_sample_count"] == 3
    assert result["training_policy"]["shadow_training_view_rebased"] is True


@pytest.mark.asyncio
async def test_local_ai_tools_rejected_challenger_advances_cumulative_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._local_tools_last_completed_shadow_count = 0
    service._local_tools_active_training_run_id = "rejected-challenger-run"
    model_rows: dict[str, dict[str, Any]] = {}

    class FakeTrainingState:
        def start_run(self, **kwargs: Any) -> None:
            for model_id in kwargs["model_ids"]:
                model_rows[model_id] = {
                    "sample_cursor": dict(kwargs["sample_cursor"]),
                    "last_finished_at": datetime.now(UTC).isoformat(),
                }

        def read(self) -> dict[str, Any]:
            return {"models": model_rows}

    class FakeLocalAITools:
        def enabled(self) -> bool:
            return True

        async def status(self) -> dict[str, Any]:
            return {
                "available": True,
                "model_bundle_available": True,
                "last_trained_completed_shadow_sample_count": 5_136,
                "last_trained_completed_trade_sample_count": 20,
                "last_trained_completed_training_decision_group_count": 5_136,
                "trained_at": (datetime.now(UTC) - timedelta(days=2)).isoformat(),
            }

    monkeypatch.setattr(
        "services.okx_training_gate.okx_training_refresh_gate",
        lambda: {"allowed": True},
    )
    service.local_ai_tools = FakeLocalAITools()
    service.model_training_state_store = FakeTrainingState()
    service._run_local_ai_tools_training_cursor_subprocess = lambda: _async_value(  # type: ignore[method-assign]
        {
            "reason": "cursor_probe_complete",
            "completed_shadow_sample_count": 19_903,
            "completed_trade_sample_count": 81,
            "completed_training_decision_group_count": 19_903,
            "training_distribution_profile": {"features": {}},
        }
    )
    training_calls = 0

    async def rejected_training() -> dict[str, Any]:
        nonlocal training_calls
        training_calls += 1
        return {
            "trained": True,
            "reason": "trained_challenger_rejected",
            "completed_shadow_sample_count": 5_136,
            "last_trained_completed_shadow_sample_count": 5_136,
            "completed_trade_sample_count": 20,
            "last_trained_completed_trade_sample_count": 20,
            "completed_training_decision_group_count": 5_136,
            "last_trained_completed_training_decision_group_count": 5_136,
        }

    service._run_local_ai_tools_training_subprocess = rejected_training  # type: ignore[method-assign]

    first = await service._maybe_train_local_ai_tools_process(force=False)
    second = await service._maybe_train_local_ai_tools_process(force=False)

    assert first["reason"] == "trained_challenger_rejected"
    assert first["training_window_completed_decision_group_count"] == 5_136
    assert first["completed_training_decision_group_count"] == 19_903
    assert first["last_trained_completed_training_decision_group_count"] == 19_903
    assert second["reason"] == "not_due"
    assert second["new_decision_group_count"] == 0
    assert training_calls == 1


@pytest.mark.asyncio
async def test_entry_execution_policy_blocks_entries_when_okx_sync_is_unhealthy() -> None:
    service = TradingService.__new__(TradingService)
    service._refresh_entry_symbol_blocks_if_stale = lambda **_kwargs: _async_value(None)
    service._okx_authoritative_sync_status_payload = lambda _now=None: {
        "status": "stale",
        "last_error": None,
        "last_requires_attention_count": 0,
        "source": "okx_private_api_current_positions",
    }

    result = await service.evaluate_entry_execution_policy(
        _decision(Action.LONG),
        "ensemble_trader",
        "paper",
        [],
    )

    assert result.passed is False
    assert result.blocker == "okx_authoritative_sync_unhealthy"
    assert result.data["stage_status"] == "blocked"
    assert result.data["execution_blocker"] == "okx_authoritative_sync_unhealthy"


@pytest.mark.asyncio
async def test_entry_execution_policy_allows_degraded_okx_sync_with_fresh_snapshot() -> None:
    service = TradingService.__new__(TradingService)
    service._refresh_entry_symbol_blocks_if_stale = lambda **_kwargs: _async_value(None)
    service._okx_authoritative_sync_status_payload = lambda _now=None: {
        "status": "degraded",
        "last_error": "TimeoutError",
        "last_requires_attention_count": 0,
        "fresh_success_available": True,
        "last_failure_covered_by_fresh_success": True,
        "source": "okx_private_api_current_positions",
    }

    class FakeEntryExecutionPipeline:
        async def evaluate(self, decision, model_name, model_mode, open_positions):
            assert decision.is_entry
            return PolicyGateResult.allow({"intent": "entry-passthrough"})

    service.entry_execution_pipeline = FakeEntryExecutionPipeline()

    result = await service.evaluate_entry_execution_policy(
        _decision(Action.LONG),
        "ensemble_trader",
        "paper",
        [],
    )

    assert result.passed is True
    assert result.data["intent"] == "entry-passthrough"


@pytest.mark.asyncio
async def test_entry_execution_policy_blocks_unverified_market_analysis_before_pipeline() -> None:
    service = TradingService.__new__(TradingService)
    service._market_analysis_only_symbols = {"BTC/USDT"}
    service._verified_entry_symbols_by_mode = {"paper": set(), "live": set()}
    service._get_model_execution_mode = lambda _model_name: "paper"
    service._market_analysis_only_can_promote = lambda _decision, **_kwargs: False

    class EntryPolicy:
        @staticmethod
        def gate_reason(_decision: DecisionOutput) -> str | None:
            return None

    service.entry_policy = EntryPolicy()
    service.entry_execution_pipeline = SimpleNamespace(
        evaluate=lambda *_args, **_kwargs: pytest.fail(
            "observation-only entry must stop before the execution pipeline"
        )
    )

    result = await service.evaluate_entry_execution_policy(
        _decision(Action.LONG),
        "ensemble_trader",
        "paper",
        [],
    )

    assert result.passed is False
    assert result.blocker == "market_analysis_only"
    assert result.data["skip_kind"] == "market_analysis_only"


@pytest.mark.asyncio
async def test_market_entry_pipeline_stops_observation_candidate_before_risk_preparation() -> None:
    service = TradingService.__new__(TradingService)
    decision = _decision(Action.LONG)
    recorded: dict[str, Any] = {}
    prepare_called = False

    service._market_analysis_only_entry_reason = (
        lambda _decision, **_kwargs: "observation-only candidate"
    )
    service._finalize_unsubmitted_entry_contract = lambda *_args: decision.raw_response

    async def record_skip(**kwargs: Any) -> None:
        recorded.update(kwargs)

    async def prepare_entry(*_args: Any, **_kwargs: Any) -> None:
        nonlocal prepare_called
        prepare_called = True

    service.market_auto_entry_processor = SimpleNamespace(record_skip=record_skip)
    service._prepare_entry_for_hard_risk = prepare_entry

    await service._run_market_entry_pipeline(
        symbol=decision.symbol,
        model_name=decision.model_name,
        decision=decision,
        decision_db_id=123,
        model_mode="paper",
        feature_vector=SimpleNamespace(symbol=decision.symbol),
        results={},
        open_positions=[],
        staged_entry_counts={},
        strategy_mode_context=None,
        market_regime_context=None,
        new_pair_pause_reason=None,
    )

    assert prepare_called is False
    assert recorded["skip_kind"] == "market_analysis_only"
    assert recorded["reason"] == "observation-only candidate"


@pytest.mark.asyncio
async def test_pre_order_facts_fail_closed_for_observation_candidate_before_executor_call() -> None:
    service = TradingService.__new__(TradingService)
    executor_calls: list[str] = []

    service._market_analysis_only_entry_reason = (
        lambda _decision, **_kwargs: "observation-only candidate"
    )

    async def executor_provider(mode: str) -> Any:
        executor_calls.append(mode)
        raise AssertionError("analysis-only candidates must not refresh execution facts")

    service._get_okx_executor_for_mode = executor_provider

    facts = await service.pre_order_execution_facts("paper", _decision(Action.LONG))

    assert executor_calls == []
    assert facts["production_eligible"] is False
    assert facts["reason"] == "market_analysis_only"
    assert facts["reasons"] == ["market_analysis_only"]


@pytest.mark.asyncio
async def test_entry_execution_policy_blocks_paper_observation_contract_in_live_mode() -> None:
    service = TradingService.__new__(TradingService)
    service._market_analysis_only_symbols = {"BTC/USDT"}
    service._verified_entry_symbols_by_mode = {
        "paper": {"BTC/USDT"},
        "live": {"BTC/USDT"},
    }

    class EntryPolicy:
        @staticmethod
        def gate_reason(_decision: DecisionOutput) -> str | None:
            return None

    service.entry_policy = EntryPolicy()
    service.entry_execution_pipeline = SimpleNamespace(
        evaluate=lambda *_args, **_kwargs: pytest.fail(
            "paper-only observation promotion must stop before live execution"
        )
    )
    decision = _decision(Action.LONG)
    decision.raw_response = {
        "market_analysis_only_contract": {
            "selected_for_market_analysis": True,
            "entry_permission": False,
            "execution_candidate_state": "execution_verified",
        },
        "entry_permission": {"granted": True},
        "normal_paper_trade": {"authorized": True},
    }

    result = await service.evaluate_entry_execution_policy(
        decision,
        "ensemble_trader",
        "live",
        [],
    )

    assert result.passed is False
    assert result.blocker == "market_analysis_only"
    assert decision.raw_response["market_analysis_only_contract"]["entry_permission"] is False


@pytest.mark.asyncio
async def test_entry_execution_policy_refreshes_positions_and_blocks_same_symbol() -> None:
    service = TradingService.__new__(TradingService)
    service.okx_sync_service = SimpleNamespace()
    service._okx_authoritative_sync_entry_block_reason = lambda: None
    service.open_positions_context_for_execution = lambda: _async_value(
        [
            {
                "symbol": "BTC/USDT",
                "side": "short",
                "quantity": 1.0,
                "is_open": True,
            }
        ]
    )
    service.entry_capacity = trading_service.EntryCapacityPolicy(
        normalize_symbol=normalize_trading_symbol
    )
    service.entry_execution_pipeline = SimpleNamespace(
        evaluate=lambda *_args, **_kwargs: _async_value(
            PolicyGateResult.allow({"intent": "entry-passthrough"})
        )
    )

    open_positions: list[dict[str, Any]] = []
    result = await service.evaluate_entry_execution_policy(
        _decision(Action.LONG),
        "ensemble_trader",
        "paper",
        open_positions,
    )

    assert result.passed is False
    assert result.blocker == "entry_capacity"
    assert open_positions[0]["symbol"] == "BTC/USDT"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("selection_reason", "pending", "blocker"),
    [
        ("paper_training_entry", "remaining_slot", "paper_training_review_capacity_full"),
        ("paper_training_entry", "same_symbol", "paper_training_same_symbol_pending_entry"),
        ("paper_training_entry", "existing_or_closing", None),
        ("paper_training_entry", "unavailable", "paper_training_pending_orders_unavailable"),
        ("paper_quality_entry", "unavailable", None),
    ],
)
async def test_entry_execution_policy_counts_pending_open_orders_only_for_training(
    selection_reason, pending, blocker,
) -> None:
    service = TradingService.__new__(TradingService)
    service.entry_capacity = trading_service.EntryCapacityPolicy(
        normalize_symbol=normalize_trading_symbol
    )
    positions = [
        {"symbol": f"ASSET{index}/USDT", "quantity": 1}
        for index in range(PAPER_TRAINING_REVIEW_GROUP_LIMIT - 1)
    ]
    refresh_positions = AsyncMock(return_value=positions)
    service.okx_sync_service = SimpleNamespace(get_open_positions_context=refresh_positions)
    service.open_positions_context_for_execution = AsyncMock(return_value=positions)
    service._okx_authoritative_sync_entry_block_reason = lambda: None
    pipeline = AsyncMock(return_value=PolicyGateResult.allow({}))
    service.entry_execution_pipeline = SimpleNamespace(evaluate=pipeline)
    fetch_orders = AsyncMock(return_value={
        "remaining_slot": [{"symbol": "ETH-USDT-SWAP", "side": "buy"}],
        "same_symbol": [{"symbol": "BTC-USDT-SWAP", "side": "buy"}],
        "existing_or_closing": [
            {"symbol": "ASSET0-USDT-SWAP", "side": "buy"},
            {"symbol": "SOL-USDT-SWAP", "side": "sell", "reduceOnly": True},
            {"symbol": "XRP-USDT-SWAP", "side": "buy", "info": {"posSide": "short"}},
        ],
        "unavailable": [],
    }[pending])
    if pending == "unavailable":
        fetch_orders.side_effect = TimeoutError()
    service.get_okx_executor_for_mode = AsyncMock(
        return_value=SimpleNamespace(get_open_orders_strict=fetch_orders)
    )
    decision = _decision(Action.LONG)
    decision.raw_response["normal_paper_trade"] = {
        "version": NORMAL_PAPER_TRADE_VERSION,
        "selection_reason": selection_reason,
    }

    result = await service.evaluate_entry_execution_policy(
        decision, "ensemble_trader", "paper", [],
    )

    assert result.passed is (blocker is None)
    assert result.blocker == blocker
    if selection_reason != "paper_training_entry":
        fetch_orders.assert_not_awaited()
    else:
        fetch_orders.assert_awaited_once_with()
        if pending != "unavailable":
            refresh_positions.assert_awaited_once_with(force_refresh=True)
    if blocker:
        assert result.data["stage_status"] == "skipped"
        pipeline.assert_not_awaited()
    else:
        pipeline.assert_awaited_once()


@pytest.mark.asyncio
async def test_entry_execution_policy_does_not_block_exit_on_okx_sync_warning() -> None:
    service = TradingService.__new__(TradingService)
    service._refresh_entry_symbol_blocks_if_stale = lambda **_kwargs: _async_value(None)
    service._okx_authoritative_sync_status_payload = lambda _now=None: {
        "status": "warning",
        "last_error": "OKX timeout",
        "last_requires_attention_count": 0,
    }

    class FakeEntryExecutionPipeline:
        async def evaluate(self, decision, model_name, model_mode, open_positions):
            assert decision.is_exit
            return PolicyGateResult.allow({"intent": "exit-passthrough"})

    service.entry_execution_pipeline = FakeEntryExecutionPipeline()

    result = await service.evaluate_entry_execution_policy(
        _decision(Action.CLOSE_LONG),
        "ensemble_trader",
        "paper",
        [],
    )

    assert result.passed is True
    assert result.data["intent"] == "exit-passthrough"


def test_shadow_backtest_service_is_not_a_trading_service_private_rule():
    assert callable(
        ShadowBacktestService(
            latest_price_provider=lambda _symbol: None,
            symbol_normalizer=lambda symbol: str(symbol or ""),
            float_parser=lambda _value, default=0.0: default,
        ).update_due
    )
    assert not hasattr(TradingService, "_create_shadow_backtests")
    assert not hasattr(TradingService, "_update_due_shadow_backtests")
    assert not hasattr(TradingService, "_record_shadow_memory_in_session")
    assert not hasattr(TradingService, "_shadow_expert_lessons")
    assert not hasattr(TradingService, "_shadow_memory_pattern")
    assert not hasattr(TradingService, "_shadow_feature_bucket")


def test_stale_entry_candidate_expirer_is_not_a_trading_service_private_rule():
    assert callable(StaleEntryCandidateExpirer(lambda _value, default=0.0: default).expire)
    assert not hasattr(TradingService, "_expire_stale_waiting_entry_candidates")


@pytest.mark.asyncio
@pytest.mark.parametrize("model_mode", ["paper", "live"])
async def test_market_shortlist_uses_selected_account_instrument_availability(
    model_mode: str,
) -> None:
    service = TradingService.__new__(TradingService)
    service._last_auto_feature_rank_diagnostics = {
        "selected": 4,
        "ranked_symbol_sample": [
            {"symbol": symbol, "selected": True}
            for symbol in ("PI/USDT", "BTC/USDT", "LUNA/USDT", "ETH/USDT")
        ],
    }

    class FakeExecutor:
        async def entry_instrument_availability_shortlist(
            self,
            symbols: list[str],
            *,
            target_count: int,
            concurrency: int,
        ) -> dict[str, Any]:
            assert target_count == len(symbols)
            assert concurrency == 4
            availability = {}
            selected = []
            for symbol in symbols:
                available = symbol in {"BTC/USDT", "ETH/USDT"}
                availability[symbol] = {
                    "available": available,
                    "reason": (
                        "okx_private_account_instrument_verified"
                        if available
                        else "okx_private_entry_instrument_unavailable"
                    ),
                    "error_code": None if available else "51001",
                    "cache_hit": False,
                }
                if available and len(selected) < target_count:
                    selected.append(symbol)
            return {
                "selected_symbols": selected,
                "availability": availability,
                "evaluated_count": len(symbols),
                "probed_count": len(symbols),
                "cache_hit_count": 0,
                "skipped_after_target_count": 0,
            }

    selected_modes: list[str] = []

    async def executor_provider(mode: str) -> FakeExecutor:
        selected_modes.append(mode)
        return FakeExecutor()

    service._get_okx_executor_for_mode = executor_provider
    features = {
        "PI/USDT": object(),
        "BTC/USDT": object(),
        "LUNA/USDT": object(),
        "ETH/USDT": object(),
    }

    selected = await service._filter_entry_instrument_shortlist(features, 2, model_mode)

    assert list(selected) == ["BTC/USDT", "ETH/USDT"]
    assert selected_modes == [model_mode]
    diagnostics = service._last_auto_feature_rank_diagnostics
    assert diagnostics["selected"] == 2
    assert diagnostics["execution_availability"]["probed_count"] == 0
    assert diagnostics["execution_availability"]["available_count"] == 2
    assert diagnostics["execution_availability"]["mode"] == model_mode
    await asyncio.sleep(0)
    assert service._verified_entry_symbols_by_mode[model_mode] == {"BTC/USDT", "ETH/USDT"}
    assert set(service._unavailable_entry_symbols_by_mode[model_mode]) == {
        "PI/USDT",
        "LUNA/USDT",
    }
    pi = next(item for item in diagnostics["ranked_symbol_sample"] if item["symbol"] == "PI/USDT")
    assert pi["selected"] is False
    assert pi["execution_candidate_state"] == "execution_unavailable"
    assert diagnostics["execution_availability"]["known_unavailable_count"] == 2
    selected_next_round = await service._filter_entry_instrument_shortlist(
        features,
        2,
        model_mode,
    )
    assert list(selected_next_round) == ["BTC/USDT", "ETH/USDT"]
    assert not hasattr(TradingService, "_is_pending_execution_reason")
    assert not hasattr(TradingService, "_pending_execution_failed_reason")
    assert not hasattr(TradingService, "_action_label")


@pytest.mark.asyncio
async def test_market_shortlist_timeout_returns_verified_cache_without_waiting_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._last_auto_feature_rank_diagnostics = {
        "selected": 2,
        "ranked_symbol_sample": [
            {"symbol": "BTC/USDT", "selected": True},
            {"symbol": "ETH/USDT", "selected": True},
        ],
    }
    service._verified_entry_symbols_by_mode = {"paper": {"BTC/USDT"}}
    refresh_started = asyncio.Event()

    class SlowExecutor:
        async def entry_instrument_availability_shortlist(self, *_args, **_kwargs):
            refresh_started.set()
            await asyncio.sleep(60)
            return {}

    async def executor_provider(_mode: str) -> SlowExecutor:
        return SlowExecutor()

    service._get_okx_executor_for_mode = executor_provider
    monkeypatch.setattr(
        trading_service,
        "MARKET_INSTRUMENT_SHORTLIST_TIMEOUT_SECONDS",
        0.01,
    )

    started = asyncio.get_running_loop().time()
    selected = await service._filter_entry_instrument_shortlist(
        {"BTC/USDT": object(), "ETH/USDT": object()},
        2,
        "paper",
    )
    elapsed = asyncio.get_running_loop().time() - started

    assert list(selected) == ["BTC/USDT", "ETH/USDT"]
    await asyncio.sleep(0)
    assert refresh_started.is_set()
    assert elapsed < 0.2
    assert service._last_auto_feature_rank_diagnostics["execution_availability"][
        "timeout"
    ] is False
    diagnostics = service._last_auto_feature_rank_diagnostics["execution_availability"]
    assert diagnostics["execution_verified_selected_count"] == 1
    assert diagnostics["analysis_only_selected_count"] == 1
    await asyncio.sleep(0.06)


def test_final_market_selection_consumes_capability_updated_after_hydration() -> None:
    service = TradingService.__new__(TradingService)
    service._get_model_execution_mode = lambda _name: "paper"
    service._verified_entry_symbols_by_mode = {"paper": {"BTC/USDT", "ETH/USDT"}}
    service._unavailable_entry_symbols_by_mode = {
        "paper": {
            "PI/USDT": {
                "available": False,
                "error_code": "51001",
                "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
            }
        }
    }
    policy = service._market_analysis_selector_policy()
    policy.history_loaded = True
    context: dict[str, Any] = {}
    candidates = {
        symbol: SimpleNamespace(symbol=symbol, current_price=100.0)
        for symbol in ("PI/USDT", "LUNA/USDT", "BTC/USDT", "ETH/USDT")
    }

    selected = service._select_market_analysis_candidates(
        candidates, 2, analysis_budget_context=context,
    )

    assert set(selected) == {"BTC/USDT", "ETH/USDT"}
    diagnostics = context["market_analysis_selection"]
    assert diagnostics["execution_verified_selected_count"] == 2
    assert diagnostics["execution_unavailable_excluded_symbols"] == ["PI/USDT"]


@pytest.mark.asyncio
async def test_market_shortlist_reuses_initialized_okx_executor_without_initialization_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._last_auto_feature_rank_diagnostics = {
        "selected": 1,
        "ranked_symbol_sample": [{"symbol": "BTC/USDT", "selected": True}],
    }
    service._okx_paper = object()
    service._verified_entry_symbols_by_mode = {"paper": {"BTC/USDT"}}
    service._unavailable_entry_symbols_by_mode = {"paper": {}}
    service._market_analysis_only_symbols = set()

    async def fail_initialization(_mode: str) -> object:
        raise AssertionError("market shortlist must reuse the initialized executor")

    service._get_okx_executor_for_mode = fail_initialization
    monkeypatch.setattr(
        service,
        "_schedule_market_instrument_availability_refresh",
        lambda *_args, **_kwargs: None,
    )

    selected = await service._filter_entry_instrument_shortlist(
        {"BTC/USDT": object()},
        1,
        "paper",
    )

    assert list(selected) == ["BTC/USDT"]


@pytest.mark.asyncio
async def test_market_shortlist_keeps_temporary_private_outage_for_analysis_only() -> None:
    service = TradingService.__new__(TradingService)
    service._last_auto_feature_rank_diagnostics = {
        "selected": 3,
        "ranked_symbol_sample": [
            {"symbol": symbol, "selected": True}
            for symbol in ("BTC/USDT", "PI/USDT", "ETH/USDT")
        ],
    }

    class FakeExecutor:
        async def entry_instrument_availability_shortlist(
            self,
            symbols: list[str],
            *,
            target_count: int,
            concurrency: int,
        ) -> dict[str, Any]:
            assert target_count == 3
            assert concurrency == 4
            return {
                "selected_symbols": [],
                "availability": {
                    "BTC/USDT": {
                        "available": None,
                        "analysis_only": True,
                        "execution_verified": False,
                        "reason": "okx_private_entry_instrument_temporarily_unverified",
                        "error_code": "50001",
                    },
                    "PI/USDT": {
                        "available": False,
                        "reason": "okx_private_entry_instrument_unavailable",
                        "error_code": "51001",
                    },
                    "ETH/USDT": {
                        "available": None,
                        "analysis_only": True,
                        "execution_verified": False,
                        "reason": "okx_private_entry_instrument_temporarily_unverified",
                        "error_code": "50001",
                    },
                },
                "evaluated_count": len(symbols),
                "probed_count": 1,
                "cache_hit_count": 0,
                "skipped_after_target_count": 0,
            }

    async def executor_provider(_mode: str) -> FakeExecutor:
        return FakeExecutor()

    service._get_okx_executor_for_mode = executor_provider
    selected = await service._filter_entry_instrument_shortlist(
        {
            "BTC/USDT": object(),
            "PI/USDT": object(),
            "ETH/USDT": object(),
        },
        3,
        "paper",
    )

    assert list(selected) == ["BTC/USDT", "ETH/USDT"]
    diagnostics = service._last_auto_feature_rank_diagnostics
    assert diagnostics["execution_availability"]["analysis_only_selected_count"] == 2
    assert diagnostics["execution_availability"]["execution_verified_selected_count"] == 0
    assert diagnostics["execution_availability"]["analysis_only_fallback_truncated_count"] == 0
    ranked = {item["symbol"]: item for item in diagnostics["ranked_symbol_sample"]}
    assert ranked["BTC/USDT"]["analysis_only"] is True
    assert ranked["BTC/USDT"]["execution_candidate_state"] == (
        "analysis_only_execution_unverified"
    )
    assert ranked["PI/USDT"]["selected"] is False
    assert ranked["PI/USDT"]["execution_candidate_state"] == "execution_unavailable"
    assert service._market_analysis_only_symbols == set()
    await asyncio.sleep(0)
    assert "PI/USDT" in service._unavailable_entry_symbols_by_mode["paper"]
    assert "BTC/USDT" not in service._unavailable_entry_symbols_by_mode["paper"]
    assert "ETH/USDT" not in service._unavailable_entry_symbols_by_mode["paper"]


@pytest.mark.asyncio
async def test_market_shortlist_keeps_bounded_unverified_tail_when_verified_candidates_exist() -> None:
    service = TradingService.__new__(TradingService)
    service._last_auto_feature_rank_diagnostics = {
        "selected": 5,
        "ranked_symbol_sample": [
            {"symbol": symbol, "selected": True}
            for symbol in ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "ADA/USDT")
        ],
    }
    service._verified_entry_symbols_by_mode = {"paper": {"BTC/USDT", "ETH/USDT"}}
    service._unavailable_entry_symbols_by_mode = {"paper": {}}
    service._market_analysis_only_symbols = set()

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            service,
            "_schedule_market_instrument_availability_refresh",
            lambda *_args, **_kwargs: None,
        )
        selected = await service._filter_entry_instrument_shortlist(
            {
                "BTC/USDT": object(),
                "ETH/USDT": object(),
                "SOL/USDT": object(),
                "XRP/USDT": object(),
                "ADA/USDT": object(),
            },
            5,
            "paper",
        )
    finally:
        monkeypatch.undo()

    assert list(selected) == [
        "BTC/USDT",
        "ETH/USDT",
        "SOL/USDT",
        "XRP/USDT",
        "ADA/USDT",
    ]
    diagnostics = service._last_auto_feature_rank_diagnostics["execution_availability"]
    assert diagnostics["execution_verified_selected_count"] == 2
    assert diagnostics["analysis_only_selected_count"] == 3
    assert diagnostics["analysis_only_fallback_limit"] == 8
    assert diagnostics["analysis_only_fallback_truncated_count"] == 0


@pytest.mark.asyncio
async def test_market_instrument_refresh_merges_candidates_while_batch_is_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._market_instrument_refresh_tasks = {}
    service._market_instrument_refresh_queue_by_mode = {"paper": []}
    service._market_instrument_refresh_status_by_mode = {}
    service._verified_entry_symbols_by_mode = {"paper": set(), "live": set()}
    service._unavailable_entry_symbols_by_mode = {"paper": {}, "live": {}}
    service._entry_unavailable_cache_persist_enabled = False
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[list[str]] = []

    class FakeExecutor:
        async def entry_instrument_availability_shortlist(
            self,
            symbols: list[str],
            *,
            target_count: int,
            concurrency: int,
        ) -> dict[str, Any]:
            assert target_count == len(symbols)
            assert concurrency == 4
            calls.append(list(symbols))
            started.set()
            await release.wait()
            return {
                "availability": {
                    symbol: {"available": True, "cache_hit": False}
                    for symbol in symbols
                },
                "evaluated_count": len(symbols),
            }

    monkeypatch.setattr(trading_service, "MARKET_INSTRUMENT_REFRESH_BATCH_SIZE", 2)
    service._schedule_market_instrument_availability_refresh(
        FakeExecutor(),
        ["A/USDT", "B/USDT", "C/USDT"],
        target_count=3,
        mode="paper",
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    service._schedule_market_instrument_availability_refresh(
        FakeExecutor(),
        ["D/USDT"],
        target_count=1,
        mode="paper",
    )
    release.set()
    await asyncio.wait_for(service._market_instrument_refresh_tasks["paper"], timeout=1)

    assert calls == [["A/USDT", "B/USDT"], ["C/USDT", "D/USDT"]]
    assert service._verified_entry_symbols_by_mode["paper"] == {
        "A/USDT",
        "B/USDT",
        "C/USDT",
        "D/USDT",
    }
    assert service._market_instrument_refresh_queue_by_mode["paper"] == []
    assert service._market_instrument_refresh_status_by_mode["paper"]["status"] == "ok"


@pytest.mark.asyncio
async def test_market_instrument_refresh_requeues_timed_out_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._market_instrument_refresh_tasks = {}
    service._market_instrument_refresh_queue_by_mode = {"paper": []}
    service._market_instrument_refresh_status_by_mode = {}
    service._verified_entry_symbols_by_mode = {"paper": set(), "live": set()}
    service._unavailable_entry_symbols_by_mode = {"paper": {}, "live": {}}
    service._entry_unavailable_cache_persist_enabled = False

    class SlowExecutor:
        async def entry_instrument_availability_shortlist(self, *_args, **_kwargs):
            await asyncio.sleep(60)

    monkeypatch.setattr(
        trading_service,
        "MARKET_INSTRUMENT_SHORTLIST_TIMEOUT_SECONDS",
        0.01,
    )
    service._schedule_market_instrument_availability_refresh(
        SlowExecutor(),
        ["A/USDT", "B/USDT"],
        target_count=2,
        mode="paper",
    )
    await asyncio.wait_for(service._market_instrument_refresh_tasks["paper"], timeout=1)

    status = service._market_instrument_refresh_status_by_mode["paper"]
    assert status["status"] == "timeout"
    assert service._market_instrument_refresh_queue_by_mode["paper"] == [
        "A/USDT",
        "B/USDT",
    ]


def test_hydration_rerank_does_not_restore_unverified_analysis_tail() -> None:
    service = TradingService.__new__(TradingService)
    service._market_analysis_only_symbols = set()
    features = {
        symbol: object()
        for symbol in ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT")
    }

    class Ranker:
        def rank(self, *_args, **_kwargs):
            return SimpleNamespace(
                selected=dict(features),
                diagnostics={
                    "analysis_only_selected_symbols": list(features),
                    "selected": len(features),
                },
            )

    service.entry_feature_ranker = Ranker()
    service._last_auto_feature_rank_diagnostics = {
        "execution_availability": {
            "unavailable": [],
            "analysis_only_execution_unverified": [
                {"symbol": "SOL/USDT"},
                {"symbol": "XRP/USDT"},
            ],
        }
    }

    selected = service._rank_auto_feature_vectors(features, limit=4)

    assert list(selected) == ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT"]
    diagnostics = service._last_auto_feature_rank_diagnostics
    assert diagnostics["execution_verified_selected_count"] == 2
    assert diagnostics["analysis_only_selected_symbols"] == ["SOL/USDT", "XRP/USDT"]
    assert diagnostics["analysis_only_fallback_truncated_count"] == 0


@pytest.mark.asyncio
async def test_market_shortlist_skips_cached_demo_unavailable_symbols_for_alternates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._last_auto_feature_rank_diagnostics = {
        "selected": 4,
        "ranked_symbol_sample": [
            {"symbol": symbol, "selected": True}
            for symbol in ("F/USDT", "CNPY/USDT", "BTC/USDT", "ETH/USDT")
        ],
    }
    service._okx_paper = object()
    service._verified_entry_symbols_by_mode = {"paper": {"BTC/USDT", "ETH/USDT"}}
    service._unavailable_entry_symbols_by_mode = {
        "paper": {
            symbol: {
                "available": False,
                "reason": "okx_private_entry_instrument_unavailable",
                "error_code": "51001",
                "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
            }
            for symbol in ("F/USDT", "CNPY/USDT")
        }
    }
    service._market_analysis_only_symbols = set()
    original_expiries = {
        symbol: facts["expires_at"]
        for symbol, facts in service._unavailable_entry_symbols_by_mode["paper"].items()
    }
    monkeypatch.setattr(
        service,
        "_schedule_market_instrument_availability_refresh",
        lambda *_args, **_kwargs: None,
    )

    selected = await service._filter_entry_instrument_shortlist(
        {
            "F/USDT": object(),
            "CNPY/USDT": object(),
            "BTC/USDT": object(),
            "ETH/USDT": object(),
        },
        2,
        "paper",
    )

    assert list(selected) == ["BTC/USDT", "ETH/USDT"]
    assert service._market_analysis_only_symbols == set()
    assert {
        symbol: facts["expires_at"]
        for symbol, facts in service._unavailable_entry_symbols_by_mode["paper"].items()
    } == original_expiries


def test_entry_unavailable_cache_survives_restart_and_expires(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from config.settings import settings

    data_dir = tmp_path / "data"
    monkeypatch.setattr(settings.__class__, "data_dir", property(lambda _self: data_dir))
    service = TradingService.__new__(TradingService)
    service._unavailable_entry_symbols_by_mode = {"paper": {}, "live": {}}
    service._entry_unavailable_cache_persist_enabled = True
    service._remember_unavailable_entry_symbol(
        "paper",
        "PI/USDT",
        {
            "available": False,
            "reason": "okx_private_entry_instrument_unavailable",
            "error_code": "51001",
        },
    )

    restored = TradingService.__new__(TradingService)
    restored._unavailable_entry_symbols_by_mode = {"paper": {}, "live": {}}
    restored._load_unavailable_entry_symbol_cache()

    assert "PI/USDT" in restored._unavailable_entry_symbols_by_mode["paper"]
    restored._unavailable_entry_symbols_by_mode["paper"]["PI/USDT"]["expires_at"] = (
        datetime.now(UTC) - timedelta(seconds=1)
    ).isoformat()
    assert restored._entry_unavailable_cache_for_mode("paper") == {}


@pytest.mark.asyncio
async def test_leverage_probe_cannot_clear_order_compliance_rejection() -> None:
    service = TradingService.__new__(TradingService)
    symbol = "RESOLV/USDT"
    service._remember_unavailable_entry_symbol(
        "paper", symbol, {
            "reason": "okx_private_entry_instrument_unavailable",
            "error_code": "51155",
        },
    )
    cached = service._entry_unavailable_cache_for_mode("paper")[symbol]
    service._remember_unavailable_entry_symbol(
        "paper", symbol, {
            "reason": "okx_private_entry_instrument_unavailable",
            "error_code": "51001",
        },
    )

    class FakeExecutor:
        async def entry_instrument_availability_shortlist(self, *_args, **_kwargs):
            return {"availability": {symbol: {"available": True}}, "evaluated_count": 1}

    service._schedule_market_instrument_availability_refresh(
        FakeExecutor(), [symbol], target_count=1, mode="paper",
    )
    await service._market_instrument_refresh_tasks["paper"]

    assert service._entry_unavailable_cache_for_mode("paper")[symbol] == cached
    assert symbol not in service._verified_entry_symbols_by_mode["paper"]
    decision = _decision(Action.LONG)
    decision.symbol = symbol
    assert await service.pre_order_execution_facts("paper", decision) == {
        "production_eligible": False,
        "available": False,
        "reason": "okx_entry_pair_compliance_restricted",
    }

    cached["expires_at"] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    service._schedule_market_instrument_availability_refresh(
        FakeExecutor(), [symbol], target_count=1, mode="paper",
    )
    await service._market_instrument_refresh_tasks["paper"]

    assert symbol not in service._entry_unavailable_cache_for_mode("paper")
    assert symbol in service._verified_entry_symbols_by_mode["paper"]


@pytest.mark.asyncio
async def test_older_shortlist_probe_cannot_clear_new_pre_order_rejection() -> None:
    service = TradingService.__new__(TradingService)
    symbol = "ETH/USDT"
    service._verified_entry_symbols_by_mode = {"paper": {symbol}, "live": {symbol}}
    observed_at = datetime.now(UTC) - timedelta(seconds=2)
    service._remember_unavailable_entry_symbol(
        "paper", symbol, {
            "reason": "okx_entry_live_execution_environment_incompatible",
            "environment_compatibility": {"blockers": ["environment_price_drift_exceeded"]},
            "generated_at": observed_at.isoformat(),
        },
    )
    assert symbol not in service._verified_entry_symbols_by_mode["paper"]
    assert symbol in service._verified_entry_symbols_by_mode["live"]

    class Executor:
        async def entry_instrument_availability_shortlist(self, *_args, **_kwargs):
            return {
                "availability": {symbol: facts},
                "evaluated_count": 1,
            }

    for offset in (-1, 0, 1):
        facts = {
            "available": True,
            "generated_at": (observed_at + timedelta(seconds=offset)).isoformat(),
            "cache_hit": offset <= 0,
        }
        service._schedule_market_instrument_availability_refresh(
            Executor(), [symbol], target_count=1, mode="paper",
        )
        await service._market_instrument_refresh_tasks["paper"]
        assert (symbol in service._entry_unavailable_cache_for_mode("paper")) is (offset <= 0)
        assert (symbol in service._verified_entry_symbols_by_mode["paper"]) is (offset > 0)


@pytest.mark.asyncio
async def test_inflight_shortlist_probe_cannot_clear_pre_order_rejection() -> None:
    service = TradingService.__new__(TradingService)
    symbol = "ETH/USDT"
    started = asyncio.Event()
    release = asyncio.Event()

    class Executor:
        async def entry_instrument_availability_shortlist(self, *_args, **_kwargs):
            started.set()
            await release.wait()
            return {
                "availability": {symbol: {
                    "available": True, "generated_at": datetime.now(UTC).isoformat(),
                }},
                "evaluated_count": 1,
            }

    service._schedule_market_instrument_availability_refresh(
        Executor(), [symbol], target_count=1, mode="paper",
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    service._remember_unavailable_entry_symbol(
        "paper", symbol, {
            "reason": "okx_entry_live_execution_environment_incompatible",
            "environment_compatibility": {"blockers": ["environment_price_drift_exceeded"]},
        },
    )
    release.set()
    await asyncio.wait_for(service._market_instrument_refresh_tasks["paper"], timeout=1)
    assert symbol in service._entry_unavailable_cache_for_mode("paper")
    assert symbol not in service._verified_entry_symbols_by_mode["paper"]


def test_legacy_transient_entry_cache_is_clamped_during_restart_migration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from config.settings import settings

    data_dir = tmp_path / "data"
    monkeypatch.setattr(settings.__class__, "data_dir", property(lambda _self: data_dir))
    data_dir.mkdir(parents=True)
    (data_dir / "entry_instrument_unavailable_cache.json").write_text(
        json.dumps(
            {
                "paper": {
                    "BIO/USDT": {
                        "available": False,
                        "reason": "okx_entry_live_execution_environment_incompatible",
                        "environment_compatibility": {
                            "blockers": ["execution_instrument_missing"]
                        },
                        "cached_at": (
                            datetime.now(UTC) - timedelta(hours=2)
                        ).isoformat(),
                        "expires_at": (
                            datetime.now(UTC) + timedelta(hours=4)
                        ).isoformat(),
                    }
                },
                "live": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    service = TradingService.__new__(TradingService)
    service._unavailable_entry_symbols_by_mode = {"paper": {}, "live": {}}
    service._load_unavailable_entry_symbol_cache()

    assert service._unavailable_entry_symbols_by_mode["paper"] == {}


def test_restart_migration_stores_shortened_future_cache_expiry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from config.settings import settings

    data_dir = tmp_path / "data"
    monkeypatch.setattr(settings.__class__, "data_dir", property(lambda _self: data_dir))
    data_dir.mkdir(parents=True)
    observed_at = datetime.now(UTC) - timedelta(seconds=10)
    (data_dir / "entry_instrument_unavailable_cache.json").write_text(
        json.dumps(
            {
                "paper": {
                    "BIO/USDT:USDT": {
                        "available": False,
                        "reason": "okx_entry_live_execution_environment_incompatible",
                        "environment_compatibility": {
                            "blockers": ["execution_instrument_missing"]
                        },
                        "generated_at": observed_at.isoformat(),
                        "cached_at": datetime.now(UTC).isoformat(),
                        "expires_at": (
                            datetime.now(UTC) + timedelta(hours=6)
                        ).isoformat(),
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    service = TradingService.__new__(TradingService)
    service._load_unavailable_entry_symbol_cache()

    restored = service._entry_unavailable_cache_for_mode("paper")["BIO/USDT"]
    assert datetime.fromisoformat(restored["expires_at"]) == (
        observed_at + timedelta(seconds=60)
    )


def test_repeated_cached_probe_does_not_renew_negative_capability_expiry() -> None:
    service = TradingService.__new__(TradingService)
    observed_at = datetime.now(UTC) - timedelta(seconds=20)
    facts = {
        "available": False,
        "reason": "okx_entry_live_execution_environment_incompatible",
        "environment_compatibility": {"blockers": ["execution_instrument_missing"]},
        "generated_at": observed_at.isoformat(),
        "cache_hit": True,
    }

    service._remember_unavailable_entry_symbol("paper", "BIO/USDT", facts, persist=False)
    first_expiry = service._entry_unavailable_cache_for_mode("paper")["BIO/USDT"]["expires_at"]
    service._remember_unavailable_entry_symbol("paper", "BIO/USDT", facts, persist=False)

    assert service._entry_unavailable_cache_for_mode("paper")["BIO/USDT"]["expires_at"] == (
        first_expiry
    )
    assert datetime.fromisoformat(first_expiry) == observed_at + timedelta(seconds=60)
    expired_facts = {
        **facts,
        "generated_at": (datetime.now(UTC) - timedelta(seconds=61)).isoformat(),
    }
    service._remember_unavailable_entry_symbol("paper", "ETH/USDT", expired_facts, persist=False)
    assert "ETH/USDT" not in service._entry_unavailable_cache_for_mode("paper")


def test_decision_final_state_ensurer_is_not_a_trading_service_private_rule():
    assert callable(
        DecisionFinalStateEnsurer(
            execution_reason_unusable_checker=lambda _reason: False,
            execution_reason_recoverer=lambda _row: None,
            model_execution_mode_provider=lambda _model_name: "paper",
        ).ensure
    )
    assert not hasattr(TradingService, "_ensure_decision_final_state")


@pytest.mark.asyncio
async def test_trading_service_position_review_boundaries_call_internal_owners():
    service = TradingService.__new__(TradingService)
    calls: list[tuple[Any, ...]] = []
    decision = _decision(Action.CLOSE_LONG)
    assessment = SimpleNamespace(warnings=[])

    def set_loop_stage(stage):
        calls.append(("stage", stage))

    async def enforce_sl_tp(feature_vectors):
        calls.append(("sl_tp", sorted(feature_vectors)))
        return [{"symbol": "BTC/USDT"}]

    class FakeSyncService:
        async def get_open_positions_context(self):
            calls.append(("open_positions",))
            return [{"symbol": "BTC/USDT"}]

    async def review_positions(
        open_positions,
        feature_vectors,
        *,
        results,
        round_decision_ids,
        position_entry_pause_reason,
        max_groups_override,
    ):
        calls.append(
            (
                "review",
                len(open_positions),
                sorted(feature_vectors),
                len(results["executions"]),
                len(round_decision_ids),
                position_entry_pause_reason,
                max_groups_override,
            )
        )
        return [("BTC/USDT", "ensemble_trader", decision, assessment, 456)], {
            ("ensemble_trader", "ETH/USDT")
        }

    async def claim_symbol(symbol, scope):
        calls.append(("claim", symbol, scope))
        return True

    def normalize_symbol(symbol):
        calls.append(("normalize", symbol))
        return "BTC/USDT"

    async def execute_candidate(
        symbol,
        model_name,
        decision_arg,
        assessment_arg,
        decision_db_id,
        results,
        *,
        open_positions=None,
    ):
        calls.append(
            (
                "execute",
                symbol,
                model_name,
                decision_arg.action.value,
                assessment_arg is assessment,
                decision_db_id,
                len(open_positions or []),
            )
        )
        return None

    async def mark_reason(decision_id, reason):
        calls.append(("reason", decision_id, reason))

    async def ensure_final(decision_id, symbol, model_name, decision_arg, results):
        calls.append(("ensure", decision_id, symbol, model_name, decision_arg.action.value))

    service._set_loop_stage = set_loop_stage  # type: ignore[method-assign]
    service._enforce_sl_tp = enforce_sl_tp  # type: ignore[method-assign]
    service.okx_sync_service = FakeSyncService()
    service._review_open_positions = review_positions  # type: ignore[method-assign]
    service._try_claim_analysis_symbol = claim_symbol  # type: ignore[method-assign]
    service._normalize_position_symbol = normalize_symbol  # type: ignore[method-assign]
    service._execute_candidate = execute_candidate  # type: ignore[method-assign]
    service._mark_decision_reason = mark_reason  # type: ignore[method-assign]
    service.decision_final_state_ensurer = SimpleNamespace(ensure=ensure_final)

    service.set_loop_stage("position")
    assert await service.enforce_sl_tp_for_position_review({"BTC/USDT": object()}) == [
        {"symbol": "BTC/USDT"}
    ]
    assert await service.open_positions_context_for_position_review() == [{"symbol": "BTC/USDT"}]
    review_result = await service.review_open_positions_for_position_service(
        [{"symbol": "BTC/USDT"}],
        {"BTC/USDT": object()},
        results={"executions": []},
        round_decision_ids={123},
        position_entry_pause_reason="paused",
        max_groups_override=3,
    )
    assert review_result[1] == {("ensemble_trader", "ETH/USDT")}
    assert await service.claim_analysis_symbol("BTC/USDT", "position")
    assert service.normalize_position_symbol("BTC/USDT") == "BTC/USDT"
    await service.execute_position_review_candidate(
        "BTC/USDT",
        "ensemble_trader",
        decision,
        assessment,
        456,
        {"executions": []},
        open_positions=[{"symbol": "BTC/USDT"}],
    )

    assert calls == [
        ("stage", "position"),
        ("sl_tp", ["BTC/USDT"]),
        ("open_positions",),
        ("review", 1, ["BTC/USDT"], 0, 1, "paused", 3),
        ("claim", "BTC/USDT", "position"),
        ("normalize", "BTC/USDT"),
        (
            "reason",
            456,
            "本轮还在分析或排队中：持仓复盘候选已进入执行队列，正在等待执行链路空闲并继续完成风控复核；尚未开始向 OKX 提交订单。",
        ),
        ("execute", "BTC/USDT", "ensemble_trader", "close_long", True, 456, 1),
        ("ensure", 456, "BTC/USDT", "ensemble_trader", "close_long"),
    ]


@pytest.mark.asyncio
async def test_trading_service_sl_tp_boundary_forwards_round_positions_when_supported():
    service = TradingService.__new__(TradingService)
    open_positions = [{"model_name": "ensemble_trader", "symbol": "BTC/USDT"}]
    calls: list[tuple[Any, ...]] = []

    async def enforce_sl_tp(feature_vectors, *, open_positions=None):
        calls.append(("sl_tp", sorted(feature_vectors), open_positions))
        return [{"symbol": "BTC/USDT"}]

    service._enforce_sl_tp = enforce_sl_tp  # type: ignore[method-assign]

    result = await service.enforce_sl_tp_for_position_review(
        {"BTC/USDT": object()},
        open_positions=open_positions,
    )

    assert result == [{"symbol": "BTC/USDT"}]
    assert calls == [("sl_tp", ["BTC/USDT"], open_positions)]


@pytest.mark.asyncio
async def test_fixed_take_profit_crossing_cannot_authorize_dynamic_exit():
    service = TradingService.__new__(TradingService)
    calls: list[tuple[Any, ...]] = []
    service._decision_count = 0

    class FakeSyncService:
        async def get_open_positions_context(self):
            return [
                {
                    "model_name": "ensemble_trader",
                    "symbol": "BTC/USDT",
                    "side": "long",
                    "is_open": True,
                    "entry_price": 100.0,
                    "current_price": 110.0,
                    "stop_loss": 90.0,
                    "take_profit": 105.0,
                    "quantity": 2.0,
                    "leverage": 2.0,
                    "unrealized_pnl": 20.0,
                    "created_at": "2026-06-09T10:00:00+00:00",
                }
            ]

    class FakePositionTime:
        def position_age_minutes(self, created_at):
            calls.append(("position_age", created_at))
            return 120.0

    class FakeProfitPeaks:
        def update(self, **kwargs):
            calls.append(("peak_update", kwargs["symbol"], kwargs["side"]))
            return {"peak_unrealized_pnl": 20.0}

        def remember_profit_exit(self, model_name, symbol, side):
            calls.append(("remember_profit_exit", model_name, symbol, side))

    async def log_decision(decision, is_paper):
        calls.append(("log_decision", decision.action.value, is_paper))
        return 321

    async def execute_candidate(
        symbol,
        model_name,
        decision,
        assessment,
        decision_db_id,
        results,
        *,
        open_positions=None,
        refresh_exit_positions=True,
    ):
        calls.append(
            (
                "execute_candidate",
                symbol,
                model_name,
                decision.action.value,
                assessment.warnings,
                decision_db_id,
                len(open_positions or []),
                refresh_exit_positions,
            )
        )
        return ExecutionResult(
            order_id="fast-close-1",
            exchange_order_id="exchange-fast-close-1",
            symbol=symbol,
            side=decision.action.value,
            order_type="market",
            quantity=2.0,
            price=110.0,
            status=OrderStatus.FILLED,
            pnl=20.0,
            raw_response={},
        )

    async def log_risk_event(level, symbol, message, model_name):
        calls.append(("risk_event", level, symbol, model_name, "PnL" in message))

    service.okx_sync_service = FakeSyncService()
    service.position_time = FakePositionTime()
    service.position_profit_peaks = FakeProfitPeaks()
    service._normalize_position_symbol = lambda symbol: str(symbol)
    service._get_model_execution_mode = lambda _model_name: "paper"
    service._log_decision = log_decision
    service._execute_candidate = execute_candidate
    service._is_exchange_confirmed_execution = lambda execution_result: (
        execution_result.status == OrderStatus.FILLED
    )
    service._is_exit_progress_execution = lambda _execution_result: False
    service._log_risk_event = log_risk_event

    feature_vectors = {
        "BTC/USDT": SimpleNamespace(
            current_price=110.0,
            returns_1=0.0,
            returns_5=0.0,
            returns_20=0.0,
            volume_ratio=1.0,
            rsi_14=55.0,
            bb_pct=0.7,
            macd_diff=0.0,
            adx_14=20.0,
        )
    }

    auto_closes = await service._enforce_sl_tp(feature_vectors)

    assert service._decision_count == 0
    assert auto_closes == []
    assert not any(call[0] == "execute_candidate" for call in calls)


@pytest.mark.asyncio
async def test_hard_protection_prefers_fresh_feature_price_over_stale_position_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    triggers: list[str] = []

    class FakePositionTime:
        def position_age_minutes(self, _created_at):
            return 5.0

    class FakeProfitPeaks:
        def update(self, **_kwargs):
            return {"peak_unrealized_pnl": 0.0}

    service.position_time = FakePositionTime()
    service.position_profit_peaks = FakeProfitPeaks()
    service._normalize_position_symbol = lambda symbol: str(symbol)

    def fake_apply(decision, _positions):
        triggers.append(str(decision.raw_response.get("fast_risk_trigger")))
        return SimpleNamespace(
            eligible=False,
            close_fraction=0.0,
            hard_risk=False,
            reason="not eligible",
            policy_provenance={},
        )

    monkeypatch.setattr("services.trading_service.apply_dynamic_exit", fake_apply)

    position = {
        "model_name": "ensemble_trader",
        "symbol": "BTC/USDT",
        "side": "long",
        "is_open": True,
        "entry_price": 100.0,
        "current_price": 110.0,
        "stop_loss": 90.0,
        "take_profit": 105.0,
        "quantity": 1.0,
        "leverage": 1.0,
        "unrealized_pnl": 10.0,
        "created_at": datetime.now(UTC) - timedelta(minutes=5),
    }
    feature = SimpleNamespace(
        current_price=100.5,
        returns_1=0.0,
        returns_5=0.0,
        returns_20=0.0,
    )

    assert await service._enforce_sl_tp({"BTC/USDT": feature}, open_positions=[position]) == []
    assert triggers == ["dynamic_position_scan"]


@pytest.mark.asyncio
@pytest.mark.parametrize("native_snapshot", [False, True])
async def test_fast_protection_keeps_valuation_and_execution_snapshot_consistent(
    monkeypatch: pytest.MonkeyPatch,
    native_snapshot: bool,
) -> None:
    service = TradingService.__new__(TradingService)
    assessed_positions: list[dict] = []
    submitted_positions: list[dict] = []
    peak_inputs: list[dict] = []
    position = {
        "model_name": "ensemble_trader",
        "symbol": "BTC/USDT",
        "side": "long",
        "entry_price": 100.0,
        "current_price": 110.0,
        "stop_loss": 90.0,
        "take_profit": 120.0,
        "quantity": 1.0,
        "unrealized_pnl": 10.0,
        "created_at": datetime.now(UTC) - timedelta(minutes=30),
    }
    if native_snapshot:
        position["protection_trigger_price"] = 89.0

    class FakeProfitPeaks:
        def update(self, **kwargs):
            peak_inputs.append(kwargs)
            return {"peak_unrealized_pnl": 12.0}

    class FakeProcessor:
        async def execute(self, **kwargs):
            submitted_positions.append(kwargs["position"])
            return SimpleNamespace(skipped=False, auto_close={"symbol": "BTC/USDT"})

    def fake_apply(_decision, positions):
        assessed_positions.extend(positions)
        return SimpleNamespace(
            eligible=True,
            close_fraction=1.0,
            hard_risk=True,
            planned_stop_crossed=True,
            funding_loss_budget_crossed=False,
            projected_funding_budget_crossed=False,
            reason="dynamic_exit_policy_passed",
            policy_provenance={},
        )

    monkeypatch.setattr("services.trading_service.apply_dynamic_exit", fake_apply)
    service.position_time = SimpleNamespace(position_age_minutes=lambda _value: 30.0)
    service.position_profit_peaks = FakeProfitPeaks()
    service.fast_risk_exit_execution_processor = FakeProcessor()
    feature = SimpleNamespace(current_price=89.0, returns_1=0.0, returns_5=0.0, returns_20=0.0)

    result = await service._enforce_sl_tp({"BTC/USDT": feature}, open_positions=[position])

    assert result == [{"symbol": "BTC/USDT"}]
    assert len(submitted_positions) == 1
    assert submitted_positions[0] is assessed_positions[0]
    expected_price = 110.0 if native_snapshot else 89.0
    assert submitted_positions[0]["current_price"] == expected_price
    assert peak_inputs[0]["current_price"] == expected_price
    assert submitted_positions[0]["unrealized_pnl"] == 10.0
    assert submitted_positions[0]["peak_unrealized_pnl"] == 12.0
    assert position["current_price"] == 110.0
    assert "peak_unrealized_pnl" not in position


@pytest.mark.asyncio
async def test_fast_dynamic_position_scan_allows_only_hard_risk_or_profit_lock(
    monkeypatch,
) -> None:
    service = TradingService.__new__(TradingService)
    calls: list[tuple[str, str, float]] = []
    hard_risk = [False]
    profit_lock = [False]
    conflicting_exit = [False]
    execution_mode = ["paper"]
    no_quote_symbols: set[str] = set()
    tracking_hard_risk_close = [False]

    class FakePositionTime:
        def position_age_minutes(self, _created_at):
            return 30.0

    class FakeProfitPeaks:
        def update(self, **_kwargs):
            return {"peak_unrealized_pnl": 0.0}

    class FakeProcessor:
        async def execute(self, **kwargs):
            calls.append(
                (
                    kwargs["symbol"],
                    kwargs["trigger"],
                    kwargs["close_fraction"],
                )
            )
            return SimpleNamespace(
                skipped=False,
                auto_close={"symbol": kwargs["symbol"]},
                profit_limit_has_no_quote=kwargs["symbol"] in no_quote_symbols,
                tracking_unfilled_paper_close=(
                    tracking_hard_risk_close[0] and kwargs["trigger"] == "stop_loss"
                ),
            )

    def fake_assess_dynamic_exit(decision, _positions):
        stop_crossed = hard_risk[0] and decision.symbol == "LTC/USDT"
        policy = {
            "eligible": True,
            "close_fraction": 0.62 if decision.symbol == "LTC/USDT" else 0.40,
            "hard_risk": stop_crossed,
            "planned_stop_crossed": stop_crossed,
            "funding_loss_budget_crossed": False,
            "projected_funding_budget_crossed": False,
            "execution_cost_complete": True,
            "current_management_contract_complete": True,
            "position_age_evidence_complete": True,
            "position_age_minutes": 30.0,
            "early_exit_observation_active": False,
            "economic_exit_evidence_complete": True,
            "exit_reassessment_ready": True,
            "lifecycle_net_pnl_usdt": 2.0 if profit_lock[0] else -2.0,
            "fee_after_unrealized_pnl_usdt": 2.0 if profit_lock[0] else -2.0,
            "gross_unrealized_pnl_usdt": 2.0 if profit_lock[0] else -2.0,
            "profit_lock_pressure": 0.3 if profit_lock[0] else 0.0,
            "profit_retrace_ratio": 0.0,
            "stop_risk_usage": 0.0,
            "continuation_deterioration": 0.0,
            "opposite_pressure": 0.2 if conflicting_exit[0] else 0.0,
            "model_exit_pressure": 0.0,
            "reason": "dynamic_exit_policy_passed",
            "policy_provenance": {},
        }
        decision.raw_response["dynamic_exit_policy"] = policy
        return SimpleNamespace(
            **policy,
            to_dict=lambda: policy,
        )

    monkeypatch.setattr(
        "services.trading_service.apply_dynamic_exit",
        fake_assess_dynamic_exit,
    )
    service.position_time = FakePositionTime()
    service.position_profit_peaks = FakeProfitPeaks()
    service.fast_risk_exit_execution_processor = FakeProcessor()
    service._get_model_execution_mode = lambda _model: execution_mode[0]
    service.position_review_stage_timeout_seconds = lambda: 55.0
    position = {
        "model_name": "ensemble_trader",
        "symbol": "LTC/USDT",
        "side": "short",
        "is_open": True,
        "entry_price": 50.0,
        "current_price": 51.0,
        "quantity": 2.0,
        "leverage": 3.0,
        "unrealized_pnl": -2.0,
        "created_at": datetime.now(UTC) - timedelta(minutes=30),
    }

    assert await service._enforce_sl_tp({}, open_positions=[position]) == []
    assert calls == []

    profit_lock[0] = True
    conflicting_exit[0] = True
    assert await service._enforce_sl_tp({}, open_positions=[position]) == []
    assert calls == []

    conflicting_exit[0] = False
    execution_mode[0] = "live"
    assert await service._enforce_sl_tp({}, open_positions=[position]) == []
    assert calls == []

    execution_mode[0] = "paper"
    peer = {**position, "symbol": "ETH/USDT"}
    assert await service._enforce_sl_tp({}, open_positions=[position, peer]) == [
        {"symbol": "LTC/USDT"}
    ]
    assert calls == [
        ("LTC/USDT", "profit_drawdown_dynamic_position_scan", 0.62)
    ]
    assert await service._enforce_sl_tp({}, open_positions=[position, peer]) == [
        {"symbol": "ETH/USDT"}
    ]
    assert calls[-1] == ("ETH/USDT", "profit_drawdown_dynamic_position_scan", 0.40)
    assert await service._enforce_sl_tp({}, open_positions=[position, peer]) == [
        {"symbol": "LTC/USDT"}
    ]

    position["current_management_contract"] = {
        "exit_execution_intent": {
            "state": "profit_lock_no_fill",
            "retry_after_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        },
    }
    assert await service._enforce_sl_tp({}, open_positions=[position, peer]) == [
        {"symbol": "ETH/USDT"}
    ]

    hard_risk[0] = True
    position["stop_loss"] = 50.5
    assert await service._enforce_sl_tp({}, open_positions=[peer, position]) == [
        {"symbol": "LTC/USDT"}
    ]
    assert calls[-1] == ("LTC/USDT", "stop_loss", 0.62)

    tracking_hard_risk_close[0] = True
    assert await service._enforce_sl_tp({}, open_positions=[peer, position]) == [
        {"symbol": "LTC/USDT"},
        {"symbol": "ETH/USDT"},
    ]
    assert [symbol for symbol, _, _ in calls[-2:]] == ["LTC/USDT", "ETH/USDT"]
    service.position_review_stage_timeout_seconds = lambda: 30.0
    assert await service._enforce_sl_tp({}, open_positions=[peer, position]) == [
        {"symbol": "LTC/USDT"},
    ]
    service.position_review_stage_timeout_seconds = lambda: 55.0
    tracking_hard_risk_close[0] = False
    assert await service._enforce_sl_tp({}, open_positions=[]) == []
    assert service._paper_profit_lock_attempts == {}

    hard_risk[0] = False
    position.pop("stop_loss")
    position.pop("current_management_contract")
    third = {**position, "symbol": "BTC/USDT"}
    no_quote_symbols.add("LTC/USDT")
    assert await service._enforce_sl_tp({}, open_positions=[position, peer, third]) == [
        {"symbol": "LTC/USDT"},
        {"symbol": "ETH/USDT"},
    ]
    assert [symbol for symbol, _, _ in calls[-2:]] == ["LTC/USDT", "ETH/USDT"]

    await service._enforce_sl_tp({}, open_positions=[])
    no_quote_symbols.update({"ETH/USDT", "BTC/USDT"})
    assert await service._enforce_sl_tp({}, open_positions=[position, peer, third]) == [
        {"symbol": "LTC/USDT"},
        {"symbol": "ETH/USDT"},
    ]
    assert [symbol for symbol, _, _ in calls[-2:]] == ["LTC/USDT", "ETH/USDT"]

    await service._enforce_sl_tp({}, open_positions=[])
    service.position_review_stage_timeout_seconds = lambda: 30.0
    calls.clear()
    assert await service._enforce_sl_tp({}, open_positions=[position, peer, third]) == [
        {"symbol": "LTC/USDT"},
    ]
    assert [symbol for symbol, _, _ in calls] == ["LTC/USDT"]
    assert {key[1] for key in service._paper_profit_lock_attempts} == {"LTC/USDT"}


@pytest.mark.asyncio
async def test_slow_position_review_skips_pending_full_paper_close() -> None:
    service = TradingService.__new__(TradingService)
    service.position_review_grouping = PositionReviewGroupingPolicy()
    service._get_model_execution_mode = lambda _model: "paper"
    position = {
        "model_name": "ensemble_trader",
        "symbol": "GMT/USDT",
        "side": "long",
        "entry_exchange_order_id": "entry-1",
        "current_management_contract": {"exit_execution_intent": {
            "key": "paper:GMT/USDT:long:entry:entry-1",
            "state": "submitted_unconfirmed",
            "native_close_order": True,
            "exchange_order_id": "exit-1",
            "requested_close_fraction": 1.0,
            "retry_after_at": (datetime.now(UTC) + timedelta(seconds=120)).isoformat(),
        }},
    }

    assert await service._review_open_positions([position], {}) == ([], set())


def test_low_risk_paper_residual_requires_a_completed_profit_lock_target() -> None:
    service = TradingService.__new__(TradingService)
    service._get_model_execution_mode = lambda _model: "paper"
    positions = [{"notional": 0.59, "entry_exchange_order_id": "entry-1", "side": "short"}]
    policy = {
        "current_management_contract_complete": True,
        "economic_exit_evidence_complete": True,
        "execution_cost_complete": True,
        "eligible": False,
        "hard_risk": False,
        "lifecycle_closed_fraction": 0.92,
        "stop_risk_usage": 0.01,
        "profit_lock_pressure": 0.27,
        "profit_lock_target_gap": 0.0,
    }
    model = "ensemble_trader"
    scan = {"dynamic_exit_policy": policy}
    assert service._paper_residual_review_identity(model, positions, scan) == ("entry-1", "short")
    for field, value in (
        ("profit_lock_target_gap", 0.01),
        ("profit_lock_target_gap", None),
        ("execution_cost_complete", False),
        ("hard_risk", True),
        ("eligible", True),
        ("stop_risk_usage", 0.5),
    ):
        scan = {"dynamic_exit_policy": {**policy, field: value}}
        assert service._paper_residual_review_identity(model, positions, scan) is None


@pytest.mark.asyncio
async def test_expired_canary_does_not_force_exit_with_incomplete_takeover_contract() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[tuple[Any, ...]] = []

    class FakePositionTime:
        def position_age_minutes(self, _created_at):
            return 30.0

    class FakeProfitPeaks:
        def update(self, **_kwargs):
            return {"peak_unrealized_pnl": 0.0}

    class FakeProcessor:
        async def execute(self, **kwargs):
            calls.append(
                (
                    kwargs["symbol"],
                    kwargs["trigger"],
                    kwargs["close_fraction"],
                )
            )
            return SimpleNamespace(
                skipped=False,
                auto_close={
                    "model_name": kwargs["model_name"],
                    "symbol": kwargs["symbol"],
                    "trigger": kwargs["trigger"],
                },
            )

    lifecycle = {
        "version": PAPER_BOOTSTRAP_POSITION_LIFECYCLE_VERSION,
        "kind": "paper_bootstrap_canary_position",
        "authorized": True,
        "execution_scope": "paper_only",
        "production_permission": False,
        "symbol": "MAGIC/USDT",
        "side": "long",
        "horizon_minutes": 10,
        "expires_at": (datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
    }
    open_positions = [
        {
            "model_name": "ensemble_trader",
            "symbol": "MAGIC/USDT",
            "side": "long",
            "execution_mode": "paper",
            "is_open": True,
            "entry_price": 0.04,
            "current_price": 0.041,
            "quantity": 9162.0,
            "leverage": 1.0,
            "unrealized_pnl": 0.0,
            "created_at": datetime.now(UTC) - timedelta(minutes=30),
            "current_management_contract": {
                "management_eligible": False,
                "blockers": ["okx_protection_evidence_incomplete"],
                "paper_canary_lifecycle": lifecycle,
            },
        }
    ]
    service.position_time = FakePositionTime()
    service.position_profit_peaks = FakeProfitPeaks()
    service.fast_risk_exit_execution_processor = FakeProcessor()

    auto_closes = await service._enforce_sl_tp({}, open_positions=open_positions)

    assert calls == []
    assert auto_closes == []


@pytest.mark.asyncio
async def test_expired_paper_training_horizon_does_not_force_settlement_exit() -> None:
    service = TradingService.__new__(TradingService)
    calls: list[tuple[Any, ...]] = []

    class FakePositionTime:
        def position_age_minutes(self, _created_at):
            return 30.0

    class FakeProfitPeaks:
        def update(self, **_kwargs):
            return {"peak_unrealized_pnl": 0.0}

    class FakeProcessor:
        async def execute(self, **kwargs):
            calls.append(
                (
                    kwargs["symbol"],
                    kwargs["trigger"],
                    kwargs["close_fraction"],
                )
            )
            return SimpleNamespace(
                skipped=False,
                auto_close={
                    "model_name": kwargs["model_name"],
                    "symbol": kwargs["symbol"],
                    "trigger": kwargs["trigger"],
                },
            )

    lifecycle = {
        "version": PAPER_TRAINING_POSITION_LIFECYCLE_VERSION,
        "kind": "normal_paper_training_position",
        "authorized": True,
        "execution_scope": "paper_only",
        "production_permission": False,
        "symbol": "PEPE/USDT",
        "side": "short",
        "horizon_minutes": 10.0,
        "expires_at": (datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
        "continuous_training_after_settlement": True,
        "loss_tolerant_for_training": True,
    }
    open_positions = [
        {
            "model_name": "ensemble_trader",
            "symbol": "PEPE/USDT",
            "side": "short",
            "execution_mode": "paper",
            "is_open": True,
            "entry_price": 0.00000284,
            "current_price": 0.00000285,
            "quantity": 1_717_000_000.0,
            "leverage": 1.0,
            "unrealized_pnl": -17.17,
            "created_at": datetime.now(UTC) - timedelta(minutes=11),
            "current_management_contract": {
                "management_eligible": False,
                "blockers": ["okx_protection_evidence_incomplete"],
                "paper_training_lifecycle": lifecycle,
            },
        }
    ]
    service.position_time = FakePositionTime()
    service.position_profit_peaks = FakeProfitPeaks()
    service.fast_risk_exit_execution_processor = FakeProcessor()

    auto_closes = await service._enforce_sl_tp({}, open_positions=open_positions)

    assert calls == []
    assert auto_closes == []


def test_entry_policy_uses_injected_decision_freshness_boundary():
    calls: list[str] = []

    class FakeFreshness:
        def stale_decision_reason(self, decision):
            calls.append(decision.symbol)
            return "stale-blocked"

    policy = EntryPolicy(decision_freshness=FakeFreshness())

    assert policy.stale_decision_reason(_decision(Action.LONG)) == "stale-blocked"
    assert calls == ["BTC/USDT"]


def test_entry_and_exit_policies_do_not_keep_legacy_orchestrator_reference():
    entry_policy = EntryPolicy()
    exit_policy = ExitPolicy()

    assert not hasattr(entry_policy, "orchestrator")
    assert not hasattr(exit_policy, "orchestrator")


def test_entry_policy_uses_injected_entry_priority_boundary():
    calls: list[tuple[str, int | None, int | None]] = []

    class FakePriority:
        def immediate_execution_reason(self, decision):
            calls.append((decision.symbol, None, None))
            return "immediate"

        def wait_sort_reason(self, decision, *, rank=None, candidate_count=None):
            calls.append((decision.symbol, rank, candidate_count))
            return "wait"

    policy = EntryPolicy(entry_priority=FakePriority())
    decision = _decision(Action.LONG)

    assert policy.immediate_execution_reason(decision) == "immediate"
    assert policy.wait_sort_reason(decision, rank=1, candidate_count=3) == "wait"
    assert calls == [("BTC/USDT", None, None), ("BTC/USDT", 1, 3)]


def test_entry_policy_uses_injected_opportunity_score_boundary():
    calls: list[tuple[str, dict[str, Any] | None]] = []

    def fake_score(decision, strategy):
        calls.append((decision.symbol, strategy))
        return 1.23

    policy = EntryPolicy(
        entry_opportunity_score=EntryOpportunityScorePolicy(fake_score),
    )
    strategy = {"min_opportunity_score": 0.95}

    assert policy.score_candidate(_decision(Action.LONG), strategy) == 1.23
    assert calls == [("BTC/USDT", strategy)]


def test_entry_policy_fails_fast_without_opportunity_score_dependency():
    policy = EntryPolicy()

    with pytest.raises(RuntimeError, match="entry_opportunity_score"):
        policy.score_candidate(_decision(Action.LONG), {})


def test_entry_policy_strategy_context_preserves_explicit_execution_mode() -> None:
    decision = _decision(Action.LONG)
    decision.raw_response = {
        "strategy_mode": {"execution_mode": "live"},
        "strategy_learning_context": {"execution_mode": "live"},
    }

    context = EntryPolicy.strategy_context_from_decision(decision, "paper")

    assert context["execution_mode"] == "paper"


def test_entry_policy_strategy_context_recovers_valid_normal_paper_contract() -> None:
    decision = _decision(Action.LONG)
    decision.raw_response = {
        "normal_paper_trade": build_normal_paper_trade_contract(
            symbol=decision.symbol,
            side="long",
            selection_reason="strategy_edge_selected",
            direction_support={
                "eligible": True,
                "selected_side": "long",
                "prediction_horizon_minutes": 5,
                "expected_net_return_pct": 0.2,
                "objective_net_return_pct": 0.1,
                "loss_probability": 0.3,
                "quant_evidence_families": ["local_ml"],
                "quant_quality_permissions": {
                    "local_ml": {
                        "paper_execution_permission": True,
                        "paper_execution_evidence": {
                            "sample_count": 20,
                            "average_return": 0.2,
                            "return_lcb": 0.1,
                            "profit_factor": 1.5,
                            "profit_factor_above_break_even": True,
                        },
                        "break_even_contract": {
                            "average_return_above_zero": True,
                            "return_lcb_above_zero": True,
                            "profit_factor_above_one": True,
                        },
                    }
                },
                "strong_expert_opposition": False,
            },
        )
    }

    context = EntryPolicy.strategy_context_from_decision(decision)

    assert context["execution_mode"] == "paper"


@pytest.mark.asyncio
async def test_entry_policy_evaluate_does_not_rescore_paper_as_live() -> None:
    observed_modes: list[str | None] = []

    class FakeScorer:
        def score_candidate(self, decision, strategy):
            observed_modes.append((strategy or {}).get("execution_mode"))
            raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
            raw["opportunity_score"] = {"score": 0.1}
            decision.raw_response = raw
            return 0.1

    class StopAfterScoring:
        @staticmethod
        def stale_decision_reason(_decision):
            return "stop-after-scoring"

    result = await EntryPolicy(
        decision_freshness=StopAfterScoring(),
        entry_opportunity_score=FakeScorer(),
    ).evaluate(
        _decision(Action.LONG),
        "ensemble_trader",
        "paper",
        [],
    )

    assert result.passed is False
    assert result.blocker == "stale_decision"
    assert observed_modes == ["paper"]


@pytest.mark.asyncio
async def test_entry_policy_uses_injected_profit_risk_sizing_boundary():
    calls: list[tuple[str, str, int]] = []

    async def fake_sizing(decision, model_mode, open_positions):
        calls.append((decision.symbol, model_mode, len(open_positions)))

    policy = EntryPolicy(
        entry_profit_risk_sizing=EntryProfitRiskSizingPolicy(fake_sizing),
    )

    await policy.apply_profit_risk_sizing(
        _decision(Action.LONG),
        "paper",
        [{"is_open": True}],
    )

    assert calls == [("BTC/USDT", "paper", 1)]


@pytest.mark.asyncio
async def test_entry_policy_allows_live_rules_canary_without_live_ml_profit_contract() -> None:
    async def fake_sizing(
        decision: DecisionOutput,
        _model_mode: str,
        _open_positions: list[dict[str, Any]],
    ) -> None:
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        raw.setdefault("opportunity_score", {})["execution_cost"] = {
            "order_size_complete": True,
            "order_notional_usdt": 8.0,
        }
        raw["profit_risk_sizing"] = {
            "production_eligible": True,
            "final_notional_usdt": 8.0,
        }
        decision.raw_response = raw

    policy = EntryPolicy(
        entry_opportunity_score=EntryOpportunityScorePolicy(lambda _decision, _strategy: 1.0),
        entry_profit_risk_sizing=EntryProfitRiskSizingPolicy(fake_sizing),
    )
    decision = _decision(Action.LONG)
    decision.raw_response = {
        "production_trade_gate": {
            "version": PRODUCTION_TRADE_GATE_VERSION,
            "can_trade": True,
            "mode": "live_rules_canary",
            "decision_authority": "rules",
            "model_can_influence": False,
            "risk": {"max_notional_usdt": 10.0},
        }
    }

    result = await policy.evaluate(
        decision,
        "ensemble_trader",
        "live",
        open_positions=[],
    )

    assert result.passed is True
    assert result.data["intent"] == "live_rules_canary_entry"
    assert "live_ml_profit_contract" not in decision.raw_response


@pytest.mark.asyncio
async def test_entry_policy_reprices_execution_cost_with_planned_order_notional() -> None:
    events: list[tuple[str, float]] = []

    class FakePriceGuard:
        async def guard_reason(
            self,
            decision: DecisionOutput,
            _model_mode: str,
        ) -> None:
            events.append(("refresh", 0.0))
            snapshot = dict(decision.feature_snapshot or {})
            snapshot.update(
                {
                    "bid": 99.9,
                    "ask": 100.1,
                    "contract_value_base": 1.0,
                    "orderbook_bids": [[99.9, 10.0]],
                    "orderbook_asks": [[100.1, 10.0]],
                }
            )
            decision.feature_snapshot = snapshot

    def fake_score(decision: DecisionOutput, _strategy: dict[str, Any] | None) -> float:
        planned = float((decision.feature_snapshot or {}).get("planned_order_notional_usdt") or 0.0)
        events.append(("score", planned))
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        raw["opportunity_score"] = {
            "score": 1.0,
            "execution_cost": {"order_size_complete": planned > 0},
        }
        decision.raw_response = raw
        return 1.0

    async def fake_sizing(
        decision: DecisionOutput,
        _model_mode: str,
        _open_positions: list[dict[str, Any]],
    ) -> None:
        sizing_count = sum(name == "sizing" for name, _value in events)
        final_notional = 100.0 if sizing_count == 0 else 80.0
        events.append(("sizing", final_notional))
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        raw["profit_risk_sizing"] = {
            "production_eligible": True,
            "final_notional_usdt": final_notional,
        }
        decision.raw_response = raw
        decision.position_size_pct = final_notional / 1000.0

    policy = EntryPolicy(
        entry_opportunity_score=EntryOpportunityScorePolicy(fake_score),
        entry_profit_risk_sizing=EntryProfitRiskSizingPolicy(fake_sizing),
        entry_price_guard=FakePriceGuard(),
    )
    decision = _decision(Action.LONG)
    decision.feature_snapshot = {"current_price": 100.0}

    await policy.prepare_dynamic_risk_contract(decision, "paper", [])

    assert events == [
        ("refresh", 0.0),
        ("score", 0.0),
        ("sizing", 100.0),
        ("score", 100.0),
        ("sizing", 80.0),
    ]
    assert decision.raw_response["execution_cost_sizing_pass"] == {
        "impact_basis_notional_usdt": 100.0,
        "final_notional_usdt": 80.0,
        "order_size_complete": True,
    }


@pytest.mark.asyncio
async def test_entry_policy_keeps_authoritative_refresh_notional_when_it_increases() -> None:
    events: list[tuple[str, float]] = []

    class FakePriceGuard:
        async def guard_reason(
            self,
            decision: DecisionOutput,
            _model_mode: str,
        ) -> None:
            decision.feature_snapshot = {
                **(decision.feature_snapshot or {}),
                "bid": 99.9,
                "ask": 100.1,
                "contract_value_base": 1.0,
                "orderbook_bids": [[99.9, 100.0]],
                "orderbook_asks": [[100.1, 100.0]],
            }

    def fake_score(decision: DecisionOutput, _strategy: dict[str, Any] | None) -> float:
        planned = float(
            (decision.feature_snapshot or {}).get("planned_order_notional_usdt") or 0.0
        )
        events.append(("score", planned))
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        raw["opportunity_score"] = {
            "score": 1.0,
            "execution_cost": {"order_size_complete": planned > 0},
        }
        decision.raw_response = raw
        return 1.0

    async def fake_sizing(
        decision: DecisionOutput,
        _model_mode: str,
        _open_positions: list[dict[str, Any]],
    ) -> None:
        sizing_count = sum(name == "sizing" for name, _value in events)
        final_notional = 0.117535 if sizing_count == 0 else 55.43876
        events.append(("sizing", final_notional))
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        risk_budget = 303.40144
        stressed_loss_fraction = 0.05
        raw["profit_risk_sizing"] = {
            "production_eligible": True,
            "risk_budget_usdt": risk_budget,
            "stressed_loss_fraction": stressed_loss_fraction,
            "planned_stressed_loss_usdt": final_notional * stressed_loss_fraction,
            "target_notional_usdt": final_notional,
            "model_requested_notional_cap_usdt": risk_budget,
            "final_notional_usdt": final_notional,
        }
        decision.raw_response = raw
        decision.position_size_pct = final_notional / 1000.0

    policy = EntryPolicy(
        entry_opportunity_score=EntryOpportunityScorePolicy(fake_score),
        entry_profit_risk_sizing=EntryProfitRiskSizingPolicy(fake_sizing),
        entry_price_guard=FakePriceGuard(),
    )
    decision = _decision(Action.LONG)
    decision.feature_snapshot = {"current_price": 100.0}

    await policy.prepare_dynamic_risk_contract(decision, "paper", [])

    assert events == [
        ("score", 0.0),
        ("sizing", 0.117535),
        ("score", 0.117535),
        ("sizing", 55.43876),
    ]
    assert decision.raw_response["profit_risk_sizing"]["final_notional_usdt"] == pytest.approx(
        55.43876
    )
    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["final_notional_usdt"] <= sizing["target_notional_usdt"]
    assert sizing["planned_stressed_loss_usdt"] <= sizing["risk_budget_usdt"]
    assert sizing["final_notional_usdt"] <= sizing["model_requested_notional_cap_usdt"]
    assert decision.raw_response["execution_cost_sizing_pass"] == {
        "impact_basis_notional_usdt": pytest.approx(0.117535),
        "final_notional_usdt": 55.43876,
        "order_size_complete": True,
    }
    assert decision.position_size_pct == pytest.approx(0.05543876)


@pytest.mark.asyncio
async def test_entry_policy_preserves_supported_exchange_minimum_after_vwap_rounding() -> None:
    planned_values: list[float] = []

    class FakePriceGuard:
        async def guard_reason(
            self,
            decision: DecisionOutput,
            _model_mode: str,
        ) -> None:
            decision.feature_snapshot = {
                **(decision.feature_snapshot or {}),
                "bid": 0.02111,
                "ask": 0.02112,
                "contract_value_base": 10.0,
                "orderbook_bids": [[0.02111, 10.0]],
                "orderbook_asks": [[0.02112, 10.0]],
            }

    def fake_score(decision: DecisionOutput, _strategy: dict[str, Any] | None) -> float:
        planned_values.append(
            float((decision.feature_snapshot or {}).get("planned_order_notional_usdt") or 0.0)
        )
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        raw["opportunity_score"] = {
            "score": 1.0,
            "execution_cost": {"order_size_complete": True},
        }
        decision.raw_response = raw
        return 1.0

    async def fake_sizing(
        decision: DecisionOutput,
        _model_mode: str,
        _open_positions: list[dict[str, Any]],
    ) -> None:
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        raw["profit_risk_sizing"] = {
            "production_eligible": True,
            "final_notional_usdt": 0.2111,
            "minimum_order_notional_usdt": 0.2112,
            "minimum_order_supported": True,
            "fill_notional_ceiling_usdt": 10.0,
        }
        decision.raw_response = raw

    policy = EntryPolicy(
        entry_opportunity_score=EntryOpportunityScorePolicy(fake_score),
        entry_profit_risk_sizing=EntryProfitRiskSizingPolicy(fake_sizing),
        entry_price_guard=FakePriceGuard(),
    )
    decision = _decision(Action.LONG)
    decision.feature_snapshot = {"current_price": 0.021115}

    await policy.prepare_dynamic_risk_contract(decision, "paper", [])

    assert planned_values[-1] == pytest.approx(0.2112)
    assert decision.raw_response["execution_cost_sizing_pass"]["impact_basis_notional_usdt"] == pytest.approx(
        0.2112
    )


@pytest.mark.asyncio
async def test_dynamic_entry_contract_is_ready_before_hard_risk_engine() -> None:
    service = TradingService.__new__(TradingService)
    events: list[str] = []

    async def allocated_balance(_mode: str, _decision: DecisionOutput | None) -> float:
        events.append("sizing")
        return 1000.0

    async def persist_raw(_decision_id: int, _raw: dict[str, Any]) -> None:
        events.append("persist")

    service.entry_policy = EntryPolicy(
        entry_profit_risk_sizing=EntryProfitRiskSizingPolicy(
            allocated_order_balance=allocated_balance,
        ),
    )
    service._mark_decision_raw_response = persist_raw  # type: ignore[method-assign]
    decision = _decision(Action.LONG)
    decision.stop_loss_pct = 0.02
    decision.take_profit_pct = 0.04
    decision.feature_snapshot = {
        "current_price": 100.0,
        "atr_pct": 0.01,
        "orderbook_ask_depth": 500.0,
        "orderbook_bid_depth": 500.0,
    }
    decision.raw_response = {
        "strategy_mode": {"drawdown_pressure": 0.0, "portfolio_correlation": {}},
        "exchange_risk_facts": {
            "production_eligible": True,
            "account_equity_usdt": 1000.0,
            "available_margin_usdt": 1000.0,
            "reported_max_leverage": 20.0,
            "target_inst_id": "BTC-USDT-SWAP",
            "contract_specs": {
                "BTC-USDT-SWAP": {
                    "ctVal": "0.01",
                    "ctMult": "1",
                    "minSz": "1",
                    "lotSz": "1",
                },
            },
            "leverage_tiers": [
                {"tier": "1", "minSz": "0", "maxSz": "1000", "maxLeverage": 20},
            ],
            "policy_provenance": {
                "source": "okx_test_facts",
                "observation_window": "current",
                "sample_count": 1,
                "generated_at": "2026-07-15T00:00:00+00:00",
                "strategy_version": "test",
                "fallback_reason": "",
            },
        },
        "opportunity_score": {
            "score": 0.2,
            "expected_net_return_pct": 0.5,
            "expected_loss_pct": 0.1,
            "server_profit_loss_probability": 0.2,
            "tail_risk_score": 0.2,
            "profit_quality_ratio": 2.0,
            "return_lcb_pct": 0.3,
            "return_distribution_contract": {
                "raw_expected_return_pct": 0.5,
                "objective_expected_return_pct": 0.3,
                "uncertainty_penalty_pct": 0.1,
                "tail_loss_penalty_pct": 0.1,
                "tail_loss_probability": 0.2,
            },
            "execution_cost": {"production_eligible": True, "total_pct": 0.1},
            "expected_net_breakdown": {
                "components": [
                    {
                        "production_eligible": True,
                        "included_in_return_distribution": True,
                        "actual_trade_calibration": {
                            "source_authority": "okx_position_history",
                            "profile_source": "symbol_side",
                            "net_return_after_all_cost_pct": {
                                "count": 3,
                                "expected": 0.2,
                                "lower_hinge": 0.1,
                            },
                            "slippage_pct": {
                                "count": 3,
                                "expected": 0.01,
                                "upper_hinge": 0.02,
                            },
                        },
                    }
                ]
            },
        },
    }
    direction_support = {
        "eligible": True,
        "selected_side": "long",
        "prediction_horizon_minutes": 15.0,
        "expected_net_return_pct": 0.5,
        "objective_net_return_pct": 0.3,
        "loss_probability": 0.2,
        "quant_evidence_families": ["local_ml"],
        "quant_quality_permissions": {
            "local_ml": {
                "paper_execution_permission": True,
                "paper_execution_evidence": {
                    "sample_count": 20,
                    "average_return": 0.2,
                    "return_lcb": 0.1,
                    "profit_factor": 1.5,
                    "profit_factor_above_break_even": True,
                },
                "break_even_contract": {
                    "average_return_above_zero": True,
                    "return_lcb_above_zero": True,
                    "profit_factor_above_one": True,
                },
            }
        },
        "strong_expert_opposition": False,
    }
    decision.raw_response["independent_direction_support"] = direction_support
    decision.raw_response["normal_paper_trade"] = build_normal_paper_trade_contract(
        symbol=decision.symbol,
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=direction_support,
    )

    await service._prepare_entry_for_hard_risk(
        decision,
        "paper",
        [],
        decision_db_id=17,
    )
    events.append("risk")
    assessment = RiskEngine().assess(
        decision,
        current_positions=[],
        account_balance=1000.0,
    )

    assert events == ["sizing", "persist", "risk"]
    assert decision.raw_response["profit_risk_sizing"]["production_eligible"] is True
    assert decision.position_size_pct > 0
    assert assessment.approved is True


@pytest.mark.asyncio
async def test_live_trade_gate_is_attached_before_dynamic_sizing() -> None:
    service = TradingService.__new__(TradingService)
    events: list[str] = []

    async def gate_snapshot(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        events.append("gate")
        return {
            "version": PRODUCTION_TRADE_GATE_VERSION,
            "mode": "live_rules_canary",
            "can_trade": True,
            "decision_authority": "rules",
            "model_can_influence": False,
            "risk": {"max_notional_usdt": 10.0},
        }

    async def prepare(
        decision_arg: DecisionOutput,
        _model_mode: str,
        *,
        open_positions: list[dict[str, Any]],
    ) -> None:
        assert open_positions == []
        assert decision_arg.raw_response["production_trade_gate"]["mode"] == ("live_rules_canary")
        events.append("sizing")

    async def persist_raw(_decision_id: int, _raw: dict[str, Any]) -> None:
        events.append("persist")

    service.production_trade_gate_snapshot = gate_snapshot  # type: ignore[method-assign]
    service.entry_policy = SimpleNamespace(prepare_dynamic_risk_contract=prepare)
    service._mark_decision_raw_response = persist_raw  # type: ignore[method-assign]
    decision = _decision(Action.LONG)

    await service._prepare_entry_for_hard_risk(
        decision,
        "live",
        [],
        decision_db_id=18,
    )

    assert events == ["gate", "sizing", "persist"]


@pytest.mark.asyncio
async def test_live_market_signal_uses_rules_instead_of_model_direction() -> None:
    service = TradingService.__new__(TradingService)

    async def gate_snapshot(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "version": PRODUCTION_TRADE_GATE_VERSION,
            "mode": "live_rules_canary",
            "can_trade": True,
            "decision_authority": "rules",
            "model_can_influence": False,
            "risk": {"max_notional_usdt": 10.0},
        }

    service.production_trade_gate_snapshot = gate_snapshot  # type: ignore[method-assign]
    decision = _decision(Action.LONG)
    decision.position_size_pct = 0.8
    decision.suggested_leverage = 20.0
    decision.feature_snapshot = {
        "current_price": 100.0,
        "atr_14": 1.0,
        "returns_1": -0.01,
        "returns_5": -0.02,
        "returns_20": -0.03,
        "macd_diff": -0.1,
        "price_vs_sma20": -0.01,
    }

    signal = await service._apply_live_rules_canary_market_signal(
        decision,
        "ensemble_trader",
        "live",
        [],
    )

    assert signal is not None and signal["action"] == "short"
    assert decision.action == Action.SHORT
    assert decision.position_size_pct == 0.0
    assert decision.suggested_leverage == 1.0
    assert decision.raw_response["model_shadow_decision"]["action"] == "long"


@pytest.mark.asyncio
async def test_entry_policy_fails_fast_without_profit_risk_sizing_dependency():
    policy = EntryPolicy()

    with pytest.raises(RuntimeError, match="entry_profit_risk_sizing"):
        await policy.apply_profit_risk_sizing(_decision(Action.LONG), "paper", [])


@pytest.mark.asyncio
async def test_entry_policy_uses_injected_price_guard_boundary():
    calls: list[str] = []

    class FakePriceGuard:
        async def guard_reason(self, decision, model_mode):
            calls.append(decision.symbol)
            assert model_mode == "paper"
            return "price-blocked"

    policy = EntryPolicy(entry_price_guard=FakePriceGuard())

    reason = await policy.pre_execution_price_guard_reason(_decision(Action.LONG), "paper")

    assert reason == "price-blocked"
    assert calls == ["BTC/USDT"]


@pytest.mark.asyncio
async def test_dynamic_risk_contract_blocks_before_sizing_when_price_guard_fails() -> None:
    events: list[str] = []

    class FakePriceGuard:
        async def guard_reason(self, _decision, _model_mode):
            events.append("price_guard")
            return "price-blocked"

    async def fake_sizing(_decision, _model_mode, _open_positions):
        events.append("sizing")

    policy = EntryPolicy(
        entry_price_guard=FakePriceGuard(),
        entry_profit_risk_sizing=EntryProfitRiskSizingPolicy(fake_sizing),
    )

    reason = await policy.prepare_dynamic_risk_contract(
        _decision(Action.LONG),
        "paper",
        [],
    )

    assert reason == "price-blocked"
    assert events == ["price_guard"]


def test_trading_service_dashboard_runtime_boundaries_expose_public_state():
    service = TradingService.__new__(TradingService)
    paper_executor = object()
    live_executor = object()
    service._okx_paper = paper_executor
    service._okx_live = live_executor
    service._decision_count = 8
    service._recent_decisions = [{"symbol": "BTC/USDT"}]

    assert service.okx_executor_for_dashboard("paper") is paper_executor
    assert service.okx_executor_for_dashboard("live") is live_executor

    service.reset_decision_runtime_state()

    assert service._decision_count == 0
    assert service._recent_decisions == []


def test_okx_backed_paper_sync_does_not_mutate_virtual_balances() -> None:
    import inspect

    source = inspect.getsource(TradingService._sync_paper_after_okx)

    assert "settings.get_initial_balance" not in source
    assert "pe._balances[" not in source
    assert "persist_balance_delta" not in source


@pytest.mark.asyncio
async def test_trading_service_dashboard_async_boundaries_call_internal_owners():
    service = TradingService.__new__(TradingService)
    calls: list[tuple[str, str]] = []

    async def balance_snapshot(mode):
        calls.append(("balance", mode))
        return {"equity": 123.0}

    async def shadow_total():
        calls.append(("shadow", "completed"))
        return 456

    service._get_okx_balance_snapshot_for_mode = balance_snapshot  # type: ignore[method-assign]
    service._completed_shadow_backtest_total = shadow_total  # type: ignore[method-assign]

    assert await service.get_okx_balance_snapshot_for_mode("live") == {"equity": 123.0}
    assert await service.completed_shadow_backtest_total() == 456
    assert calls == [("balance", "live"), ("shadow", "completed")]


@pytest.mark.asyncio
async def test_paper_balance_snapshot_refuses_virtual_account_without_okx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)
    service._okx_paper = None
    service._okx_live = None
    service._okx_balance_snapshot_cache = {}

    class FakePaperExecutor:
        async def get_account_summary(self, model_name: str) -> dict[str, Any]:
            assert model_name == "ensemble_trader"
            return {
                "available_balance": 1234.5,
                "used_margin": 100.0,
                "wallet_balance": 1334.5,
                "equity": 1320.0,
            }

    service.paper_executor = FakePaperExecutor()

    async def raise_okx_down(_mode: str):
        raise RuntimeError("OKX down")

    service._get_okx_executor_for_mode = raise_okx_down

    class UnavailableFallbackExecutor:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def initialize(self) -> None:
            raise RuntimeError("OKX down")

        async def shutdown(self) -> None:
            pass

    monkeypatch.setattr(trading_service, "OKXExecutor", UnavailableFallbackExecutor)

    snapshot = await service._get_okx_balance_snapshot_for_mode("paper")

    assert snapshot is None


@pytest.mark.asyncio
async def test_okx_balance_snapshot_reuses_fresh_cache_between_calls() -> None:
    service = TradingService.__new__(TradingService)
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)
    service._okx_live = None
    service._okx_balance_snapshot_cache = {}
    service._okx_balance_snapshot_locks = {}

    class CountingExecutor:
        def __init__(self) -> None:
            self.calls = 0

        async def get_balance_snapshot(self, _asset: str) -> dict[str, Any]:
            self.calls += 1
            return {
                "free": 12.0,
                "used": 3.0,
                "total": 15.0,
                "cash": 15.0,
                "equity": 16.0,
                "allocatable": 16.0,
            }

    executor = CountingExecutor()
    service._okx_paper = executor

    first = await service._get_okx_balance_snapshot_for_mode("paper")
    second = await service._get_okx_balance_snapshot_for_mode("paper")

    assert (
        first
        == second
        == {
            "free": 12.0,
            "used": 3.0,
            "total": 15.0,
            "cash": 15.0,
            "equity": 16.0,
            "allocatable": 16.0,
        }
    )
    assert executor.calls == 1


@pytest.mark.asyncio
async def test_okx_balance_snapshot_retries_transient_50001_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trading_service, "OKX_BALANCE_TRANSIENT_RETRY_DELAY_SECONDS", 0.0)
    service = TradingService.__new__(TradingService)
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)
    service._okx_live = None
    service._okx_balance_snapshot_cache = {}
    service._okx_balance_snapshot_locks = {}

    class Flaky50001Executor:
        def __init__(self) -> None:
            self.calls = 0

        async def get_balance_snapshot(self, _asset: str) -> dict[str, Any]:
            self.calls += 1
            if self.calls < 3:
                return {
                    "free": 0.0,
                    "used": 0.0,
                    "total": 0.0,
                    "error": 'okx {"code":"50001","data":[],"msg":"Service temporarily unavailable"}',
                }
            return {
                "free": 3831.17,
                "used": 0.0,
                "total": 3831.17,
                "cash": 3831.17,
                "equity": 3831.17,
                "allocatable": 3831.17,
            }

    executor = Flaky50001Executor()
    service._okx_paper = executor

    snapshot = await service._get_okx_balance_snapshot_for_mode("paper")

    assert snapshot == {
        "free": 3831.17,
        "used": 0.0,
        "total": 3831.17,
        "cash": 3831.17,
        "equity": 3831.17,
        "allocatable": 3831.17,
    }
    assert executor.calls == 3


@pytest.mark.asyncio
async def test_okx_balance_snapshot_does_not_retry_non_temporary_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trading_service, "OKX_BALANCE_TRANSIENT_RETRY_DELAY_SECONDS", 0.0)
    service = TradingService.__new__(TradingService)
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)
    service._okx_live = None
    service._okx_balance_snapshot_cache = {}
    service._okx_balance_snapshot_locks = {}

    class NonTransientErrorExecutor:
        def __init__(self) -> None:
            self.calls = 0

        async def get_balance_snapshot(self, _asset: str) -> dict[str, Any]:
            self.calls += 1
            return {
                "free": 0.0,
                "used": 0.0,
                "total": 0.0,
                "error": "Invalid API key",
            }

    class UnavailableFallbackExecutor:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def initialize(self) -> None:
            raise RuntimeError("fallback disabled")

        async def shutdown(self) -> None:
            pass

    monkeypatch.setattr(trading_service, "OKXExecutor", UnavailableFallbackExecutor)
    executor = NonTransientErrorExecutor()
    service._okx_paper = executor

    snapshot = await service._get_okx_balance_snapshot_for_mode("paper")

    assert snapshot is None
    assert executor.calls == 1


@pytest.mark.asyncio
async def test_okx_balance_snapshot_waits_for_inflight_refresh_without_account_gap() -> None:
    service = TradingService.__new__(TradingService)
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)
    service._okx_live = None
    service._okx_balance_snapshot_cache = {}
    service._okx_balance_snapshot_locks = {}

    refresh_started = asyncio.Event()
    release_refresh = asyncio.Event()

    class SlowExecutor:
        async def get_balance_snapshot(self, _asset: str) -> dict[str, Any]:
            refresh_started.set()
            await release_refresh.wait()
            return {
                "free": 12.0,
                "used": 3.0,
                "total": 15.0,
                "cash": 15.0,
                "equity": 16.0,
                "allocatable": 16.0,
            }

    service._okx_paper = SlowExecutor()
    first_task = asyncio.create_task(service._get_okx_balance_snapshot_for_mode("paper"))
    await asyncio.wait_for(refresh_started.wait(), timeout=0.2)
    second_task = asyncio.create_task(service._get_okx_balance_snapshot_for_mode("paper"))
    await asyncio.sleep(0)
    assert second_task.done() is False

    release_refresh.set()
    first, second = await asyncio.gather(first_task, second_task)

    assert first is not None
    assert second is not None
    assert second["equity"] == 16.0
    assert second.get("error") is None


@pytest.mark.asyncio
async def test_entry_risk_facts_reuses_verified_cached_balance_when_native_refresh_is_empty() -> None:
    service = TradingService.__new__(TradingService)
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)

    class EmptyBalanceExecutor:
        async def entry_risk_facts(self, _symbol: str, _positions: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "production_eligible": False,
                "account_equity_usdt": 0.0,
                "available_margin_usdt": 0.0,
                "policy_provenance": {
                    "fallback_reason": "okx_account_equity_missing,okx_available_margin_missing"
                },
            }

    async def executor_provider(_mode: str) -> EmptyBalanceExecutor:
        return EmptyBalanceExecutor()

    service._get_okx_executor_for_mode = executor_provider
    service._okx_balance_snapshot_cache = {
        "paper": {
            "snapshot": {"free": 5345.0, "equity": 5345.0},
            "fetched_at": datetime.now(UTC),
        }
    }
    service._okx_authoritative_sync_status_payload = lambda: {"status": "ok"}

    facts = await service.entry_exchange_risk_facts(
        "paper",
        SimpleNamespace(symbol="LINK/USDT"),
        [],
    )

    assert facts["production_eligible"] is True
    assert facts["account_equity_usdt"] == pytest.approx(5345.0)
    assert facts["available_margin_usdt"] == pytest.approx(5345.0)
    assert facts["requires_final_balance_recheck"] is True
    assert facts["balance_source"] == "cached_okx_balance_snapshot"


@pytest.mark.asyncio
async def test_okx_balance_snapshot_returns_stale_cache_while_refresh_in_progress() -> None:
    service = TradingService.__new__(TradingService)
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)
    service._okx_live = None
    service._okx_paper = None
    service._okx_balance_snapshot_cache = {
        "paper": {
            "snapshot": {
                "free": 12.0,
                "used": 3.0,
                "total": 15.0,
                "cash": 15.0,
                "equity": 16.0,
                "allocatable": 16.0,
            },
            "fetched_at": datetime.now(UTC) - timedelta(seconds=30),
        }
    }
    lock = asyncio.Lock()
    await lock.acquire()
    service._okx_balance_snapshot_locks = {"paper": lock}

    try:
        snapshot = await service._get_okx_balance_snapshot_for_mode("paper")
    finally:
        lock.release()

    assert snapshot is not None
    assert snapshot["free"] == 12.0
    assert snapshot["stale"] is True
    assert snapshot["error"] == "OKX balance refresh already in progress"


@pytest.mark.asyncio
async def test_market_allocated_order_balance_uses_cached_okx_snapshot_without_fresh_pull() -> None:
    service = TradingService.__new__(TradingService)
    service._okx_balance_snapshot_cache = {
        "paper": {
            "snapshot": {"free": 88.0, "allocatable": 100.0, "equity": 100.0},
            "fetched_at": datetime.now(UTC),
        }
    }

    class Accounting:
        async def allocated_order_balance(self, *_args, **_kwargs):
            raise AssertionError("market sizing must not perform a fresh OKX balance pull")

    service.account_accounting_service = Accounting()
    token = trading_service._analysis_scope_context.set("market")
    try:
        balance = await service.allocated_order_balance("paper")
    finally:
        trading_service._analysis_scope_context.reset(token)

    assert balance == 88.0


@pytest.mark.asyncio
async def test_market_allocated_order_balance_schedules_refresh_when_cache_is_cold() -> None:
    service = TradingService.__new__(TradingService)
    service._okx_balance_snapshot_cache = {}
    refresh_calls: list[str] = []
    service._schedule_okx_balance_snapshot_refresh_for_new_pair_pause = (  # type: ignore[method-assign]
        lambda mode: refresh_calls.append(mode)
    )

    class Accounting:
        async def allocated_order_balance(self, *_args, **_kwargs):
            raise AssertionError("cold market sizing must not block on OKX balance")

    service.account_accounting_service = Accounting()
    token = trading_service._analysis_scope_context.set("market")
    try:
        balance = await service.allocated_order_balance("paper")
    finally:
        trading_service._analysis_scope_context.reset(token)

    assert balance == 0.0
    assert refresh_calls == ["paper"]


@pytest.mark.asyncio
async def test_paper_new_pair_pause_treats_missing_okx_balance_snapshot_as_advisory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)
    service._get_model_execution_mode = lambda _model_name: "paper"
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service.execution_allocation_state = lambda _mode: _async_value({"total_pnl": 0.0})
    service.paper_executor = None
    service._okx_paper = None
    service._okx_live = None
    service._okx_balance_snapshot_cache = {}
    service._get_okx_executor_for_mode = lambda _mode: _async_value(None)
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(is_open=False, get_state=lambda: {}),
        position_checker=SimpleNamespace(entry_capacity_reason=lambda **_kwargs: None),
    )
    service._okx_authoritative_sync_entry_block_reason = lambda: None
    refresh_calls: list[str] = []
    service._schedule_okx_balance_snapshot_refresh_for_new_pair_pause = (  # type: ignore[method-assign]
        lambda mode: refresh_calls.append(mode)
    )

    class UnavailableFallbackExecutor:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def initialize(self) -> None:
            raise RuntimeError("OKX down")

        async def shutdown(self) -> None:
            pass

    monkeypatch.setattr(trading_service, "OKXExecutor", UnavailableFallbackExecutor)

    snapshot = await service._get_okx_balance_snapshot_for_mode("paper")
    reason = await service._new_pair_analysis_pause_reason(
        "ensemble_trader",
        open_positions=[],
    )

    assert snapshot is None
    assert reason is None
    assert refresh_calls == ["paper"]


@pytest.mark.asyncio
async def test_new_pair_pause_context_reuses_short_lived_cached_balance_checks() -> None:
    service = TradingService.__new__(TradingService)
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._get_model_execution_mode = lambda _model_name: "paper"
    service._okx_authoritative_sync_entry_block_reason = lambda: None
    service._new_pair_pause_context_cache = {}
    allocation_calls = 0
    service._okx_balance_snapshot_cache = {
        "paper": {
            "snapshot": {"free": 1000.0, "allocatable": 1000.0, "equity": 1000.0},
            "fetched_at": datetime.now(UTC),
        }
    }

    async def allocation_state(_mode: str):
        nonlocal allocation_calls
        allocation_calls += 1
        return {"total_pnl": 0.0}

    service.execution_allocation_state = allocation_state  # type: ignore[method-assign]
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(is_open=False, get_state=lambda: {}),
        position_checker=SimpleNamespace(entry_capacity_reason=lambda **_kwargs: None),
    )

    first = await service._new_pair_analysis_pause_reason(
        "ensemble_trader",
        open_positions=[{"symbol": "BTC/USDT", "side": "long", "is_open": True}],
    )
    second = await service._new_pair_analysis_pause_reason(
        "ensemble_trader",
        open_positions=[{"symbol": "BTC/USDT", "side": "long", "is_open": True}],
    )

    assert first is None
    assert second == ""
    assert allocation_calls == 0


@pytest.mark.asyncio
async def test_new_pair_pause_does_not_cache_circuit_breaker_block() -> None:
    service = TradingService.__new__(TradingService)
    service._new_pair_pause_context_cache = {
        ("ensemble_trader", "paper", ()): {
            "created_at": datetime.now(UTC),
            "reason": "",
        }
    }
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(
            is_open=True,
            get_state=lambda: {"tripped_reason": "daily loss"},
        )
    )

    reason = await service._new_pair_analysis_pause_reason("ensemble_trader", open_positions=[])

    assert "风险熔断已开启" in str(reason)
    assert "daily loss" in str(reason)


@pytest.mark.asyncio
async def test_market_new_pair_pause_does_not_start_slow_context_refresh() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._get_model_execution_mode = lambda _model_name: "paper"
    service._okx_authoritative_sync_entry_block_reason = lambda: None
    service._new_pair_pause_context_cache = {}
    refresh_calls: list[dict[str, Any]] = []
    service._schedule_new_pair_pause_context_refresh = (  # type: ignore[method-assign]
        lambda **kwargs: refresh_calls.append(kwargs)
    )
    service.risk_engine = SimpleNamespace(
        circuit_breaker=SimpleNamespace(is_open=False, get_state=lambda: {}),
    )

    reason = await service._new_pair_analysis_pause_reason(
        "ensemble_trader",
        open_positions=[{"symbol": "BTC/USDT", "side": "long", "is_open": True}],
        allow_background_refresh=True,
    )

    assert reason is None
    assert refresh_calls == []


@pytest.mark.asyncio
async def test_latest_price_uses_ws_cache_before_okx_rest() -> None:
    service = TradingService.__new__(TradingService)
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")

    class FailingRestClient:
        async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
            raise AssertionError(f"REST should not be called for cached {symbol}")

    service.data_service = SimpleNamespace(
        ws_client=SimpleNamespace(
            latest_tickers={"BTC/USDT": {"last_price": 43210.5}},
        ),
        rest_client=FailingRestClient(),
    )

    price = await service._latest_price_for_symbol("BTC/USDT")

    assert price == 43210.5


@pytest.mark.asyncio
async def test_latest_price_falls_back_to_feature_vector_when_okx_rest_fails() -> None:
    service = TradingService.__new__(TradingService)
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")

    class FailingRestClient:
        async def fetch_ticker(self, _symbol: str) -> dict[str, Any]:
            raise RuntimeError("okx public instruments timeout")

    async def get_feature_vector(symbol: str) -> SimpleNamespace:
        assert symbol == "ETH/USDT"
        return SimpleNamespace(current_price=3210.75)

    service.data_service = SimpleNamespace(
        ws_client=SimpleNamespace(latest_tickers={}),
        rest_client=FailingRestClient(),
        get_feature_vector=get_feature_vector,
    )

    price = await service._latest_price_for_symbol("ETH/USDT")

    assert price == 3210.75


def test_auto_scan_feature_budget_rotates_market_pool_and_keeps_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._auto_scan_feature_cursor = 0
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MULTIPLIER", 2)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MIN", 4)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MAX", 20)
    symbols = [f"S{i}/USDT" for i in range(10)]

    first = service._budget_auto_scan_feature_symbols(
        symbols,
        ["S8/USDT"],
        configured_limit=2,
    )
    second = service._budget_auto_scan_feature_symbols(
        symbols,
        ["S8/USDT"],
        configured_limit=2,
    )

    assert "S8/USDT" in first
    assert "S8/USDT" in second
    assert len(first) == 5
    assert len(second) == 5
    assert first != second
    assert first[1:] == ["S0/USDT", "S1/USDT", "S2/USDT", "S3/USDT"]
    assert second[1:] == ["S4/USDT", "S5/USDT", "S6/USDT", "S7/USDT"]
    assert service._last_auto_feature_fetch_budget_diagnostics["read_only"] is True
    assert service._last_auto_feature_fetch_budget_diagnostics["is_entry_gate"] is False
    assert (
        service._last_auto_feature_fetch_budget_diagnostics["selected_market_feature_fetch_count"]
        == 4
    )


def test_runtime_market_fetch_limit_preserves_expanded_rotation_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MAX", 64)

    assert service._runtime_market_fetch_limit(8, {
        "selected_market_feature_fetch_count": 48,
    }) == 48
    assert service._runtime_market_fetch_limit(8, {
        "target_market_feature_fetch_count": 32,
    }) == 32


def test_runtime_market_fetch_limit_falls_back_to_configured_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MAX", 16)

    assert service._runtime_market_fetch_limit(8, {}) == 8
    assert service._runtime_market_fetch_limit(8, {
        "selected_market_feature_fetch_count": 48,
    }) == 16


def test_market_scan_pool_keeps_deferred_symbols_before_activity_ranked_rows() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = (
        lambda symbol: str(symbol or "").replace(":USDT", "").upper()
    )
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service.market_analysis_defer_tracker.defer("LOW/USDT", "shortlist_capacity")

    available = [
        {"symbol": "BTC/USDT:USDT"},
        {"symbol": "ETH/USDT:USDT"},
        {"symbol": "LOW/USDT:USDT"},
    ]

    assert service._market_scan_pool_symbols(available, pool_limit=2) == [
        "LOW/USDT:USDT",
        "BTC/USDT:USDT",
    ]


def test_market_scan_pool_caps_deferred_candidates_without_dropping_head_order() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "").upper()
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service.market_analysis_defer_tracker.defer_many(
        ["D1/USDT", "D2/USDT", "D3/USDT"],
        "shortlist_capacity",
    )

    available = [
        {"symbol": "D1/USDT"},
        {"symbol": "D2/USDT"},
        {"symbol": "D3/USDT"},
        {"symbol": "BTC/USDT"},
    ]

    assert service._market_scan_pool_symbols(available, pool_limit=2) == [
        "D1/USDT",
        "D2/USDT",
    ]


def test_auto_scan_feature_budget_reserves_rotation_when_verified_pool_fills_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verified symbols must not consume the whole small runtime fetch cap."""

    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._get_model_execution_mode = lambda _model_name: "paper"
    service._auto_scan_feature_cursor = 0
    service._verified_entry_symbols_by_mode = {
        "paper": {f"S{i}/USDT" for i in range(8)},
    }
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MULTIPLIER", 1)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MIN", 8)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MAX", 8)
    symbols = [f"S{i}/USDT" for i in range(20)]

    first = service._budget_auto_scan_feature_symbols(symbols, [], configured_limit=8)
    second = service._budget_auto_scan_feature_symbols(symbols, [], configured_limit=8)

    assert first[:4] == ["S0/USDT", "S1/USDT", "S2/USDT", "S3/USDT"]
    assert first[4:] == ["S8/USDT", "S9/USDT", "S10/USDT", "S11/USDT"]
    assert second[:4] == first[:4]
    assert second[4:] == ["S12/USDT", "S13/USDT", "S14/USDT", "S15/USDT"]
    assert service._last_auto_feature_fetch_budget_diagnostics["priority_budget"] == 4
    assert service._last_auto_feature_fetch_budget_diagnostics["rotating_symbol_reserve"] == 4


@pytest.mark.parametrize("mode", ["paper", "live"])
def test_auto_scan_feature_priority_preserves_verified_paper_slots(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "").replace(":USDT", "")
    service._get_model_execution_mode = lambda _model_name: mode
    service._auto_scan_feature_cursor = 0
    service._verified_entry_symbols_by_mode = {mode: {"S6/USDT", "S7/USDT"}}
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service.market_analysis_defer_tracker.defer_many(
        ["S0/USDT", "S1/USDT", "S2/USDT", "S7/USDT"],
        "shortlist_capacity",
    )
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MIN", 4)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MAX", 4)
    symbols = [f"S{i}/USDT:USDT" for i in range(8)] + ["POS/USDT:USDT"]
    expected_priority = (
        ["S7/USDT:USDT", "S6/USDT:USDT"]
        if mode == "paper"
        else ["S0/USDT:USDT", "S1/USDT:USDT"]
    )

    first = service._budget_auto_scan_feature_symbols(
        symbols, ["POS/USDT"], configured_limit=4,
    )
    second = service._budget_auto_scan_feature_symbols(
        symbols, ["POS/USDT"], configured_limit=4,
    )

    assert first[:3] == second[:3] == ["POS/USDT:USDT", *expected_priority]
    assert len(first) == len(second) == 5
    assert set(first[3:]).isdisjoint(second[3:])
    diagnostics = service._last_auto_feature_fetch_budget_diagnostics
    assert diagnostics["selected_verified_priority_symbol_count"] == (2 if mode == "paper" else 0)
    assert diagnostics["rotating_symbol_reserve"] == 2


def test_paper_feature_budget_skips_confirmed_unavailable_market_symbols() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._get_model_execution_mode = lambda _model_name: "paper"
    service._auto_scan_feature_cursor = 0
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    service._remember_unavailable_entry_symbol("paper", "AKE/USDT", {"error_code": "51001"})
    service._remember_unavailable_entry_symbol("paper", "POS/USDT", {"error_code": "51001"})
    service._remember_unavailable_entry_symbol(
        "paper", "BTC/USDT", {
            "reason": "okx_entry_live_execution_environment_incompatible",
            "environment_compatibility": {"blockers": ["environment_price_missing"]},
        },
    )
    symbols = ["AKE/USDT", "BTC/USDT", "POS/USDT"]

    selected = service._budget_auto_scan_feature_symbols(
        symbols, ["POS/USDT"], configured_limit=4,
    )

    assert selected == ["POS/USDT", "BTC/USDT"]
    assert (
        service._last_auto_feature_fetch_budget_diagnostics[
            "definitively_unavailable_market_symbol_count"
        ] == 1
    )


def test_auto_scan_feature_budget_prioritizes_deferred_candidate_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._auto_scan_feature_cursor = 0
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service.market_analysis_defer_tracker.defer("S7/USDT", "round_budget")
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MULTIPLIER", 2)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MIN", 4)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MAX", 20)

    selected = service._budget_auto_scan_feature_symbols(
        [f"S{i}/USDT" for i in range(10)],
        [],
        configured_limit=2,
    )

    assert selected[0] == "S7/USDT"
    assert (
        service._last_auto_feature_fetch_budget_diagnostics["deferred_candidate_symbol_count"] == 1
    )


def test_auto_scan_feature_budget_retries_shortlist_capacity_for_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._auto_scan_feature_cursor = 0
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service.market_analysis_defer_tracker.defer("S7/USDT", "shortlist_capacity")
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MULTIPLIER", 2)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MIN", 4)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MAX", 20)

    selected = service._budget_auto_scan_feature_symbols(
        [f"S{i}/USDT" for i in range(10)],
        [],
        configured_limit=2,
    )

    assert selected[0] == "S7/USDT"
    assert (
        service._last_auto_feature_fetch_budget_diagnostics[
            "deferred_candidate_symbol_count"
        ]
        == 1
    )


def test_auto_scan_feature_budget_moves_repeated_failures_behind_waiting_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._get_model_execution_mode = lambda _model_name: "paper"
    service._auto_scan_feature_cursor = 0
    service._verified_entry_symbols_by_mode = {"paper": set()}
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service.market_analysis_defer_tracker.defer_many(
        [f"S{i}/USDT" for i in range(6)],
        "round_budget",
    )
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MULTIPLIER", 2)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MIN", 4)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MAX", 4)

    first = service._budget_auto_scan_feature_symbols(
        [f"S{i}/USDT" for i in range(8)],
        [],
        configured_limit=2,
    )
    service.market_analysis_defer_tracker.defer_many(first, "feature_unavailable")
    second = service._budget_auto_scan_feature_symbols(
        [f"S{i}/USDT" for i in range(8)],
        [],
        configured_limit=2,
    )

    assert first == ["S0/USDT", "S1/USDT", "S2/USDT", "S3/USDT"]
    assert second[:2] == ["S4/USDT", "S5/USDT"]


def test_auto_scan_feature_budget_expands_discovery_without_lowering_entry_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._auto_scan_feature_cursor = 0
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MULTIPLIER", 5)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MIN", 48)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MAX", 64)
    symbols = [f"S{i}/USDT" for i in range(120)]

    selected = service._budget_auto_scan_feature_symbols(
        symbols,
        [],
        configured_limit=8,
    )

    assert len(selected) == 48
    diagnostics = service._last_auto_feature_fetch_budget_diagnostics
    assert diagnostics["selected_market_feature_fetch_count"] == 48
    assert diagnostics["configured_market_symbol_limit"] == 8
    assert diagnostics["pool_min"] == 48
    assert diagnostics["pool_max"] == 64
    assert diagnostics["is_entry_gate"] is False
    assert "not entry permission" in diagnostics["diagnostic_boundary"]


def test_auto_scan_feature_budget_bootstraps_major_symbols_for_private_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._get_model_execution_mode = lambda _model_name: "paper"
    service._auto_scan_feature_cursor = 0
    service._verified_entry_symbols_by_mode = {"paper": set()}
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MULTIPLIER", 2)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MIN", 4)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MAX", 20)
    symbols = ["S0/USDT", "BTC/USDT", "S1/USDT", "ETH/USDT", "S2/USDT", "S3/USDT"]

    selected = service._budget_auto_scan_feature_symbols(symbols, [], configured_limit=2)

    assert "BTC/USDT" in selected
    assert "ETH/USDT" in selected
    assert len(selected) == 4
    assert service._last_auto_feature_fetch_budget_diagnostics["bootstrap_major_symbol_count"] == 2
    assert (
        service._last_auto_feature_fetch_budget_diagnostics["selected_priority_symbol_count"] == 2
    )


@pytest.mark.parametrize("model_mode", ["paper", "live"])
def test_auto_scan_feature_budget_keeps_verified_execution_symbols_in_discovery_pool(
    monkeypatch: pytest.MonkeyPatch,
    model_mode: str,
) -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._get_model_execution_mode = lambda _model_name: model_mode
    service._auto_scan_feature_cursor = 0
    service._verified_entry_symbols_by_mode = {model_mode: {"S9/USDT"}}
    service.entry_symbol_universe = SimpleNamespace(
        dedupe_symbols=lambda symbols: list(dict.fromkeys(symbols))
    )
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MULTIPLIER", 2)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MIN", 4)
    monkeypatch.setattr(trading_service, "AUTO_SCAN_FEATURE_FETCH_POOL_MAX", 20)
    symbols = [f"S{i}/USDT" for i in range(10)]

    first = service._budget_auto_scan_feature_symbols(symbols, [], configured_limit=2)
    second = service._budget_auto_scan_feature_symbols(symbols, [], configured_limit=2)

    assert "S9/USDT" in first
    assert "S9/USDT" in second
    assert len(first) == 4
    assert len(second) == 4
    assert first[1:] != second[1:]
    diagnostics = service._last_auto_feature_fetch_budget_diagnostics
    assert diagnostics["verified_execution_symbol_count"] == 1
    assert diagnostics["execution_mode"] == model_mode


def test_market_reranking_preserves_same_round_execution_capability_evidence() -> None:
    service = TradingService.__new__(TradingService)
    service._market_analysis_only_symbols = set()
    availability = {
        "mode": "paper",
        "available_count": 1,
        "known_unavailable_count": 1,
        "unavailable": [{"symbol": "PI/USDT", "error_code": "51001"}],
        "analysis_only_execution_unverified": [{"symbol": "ETH/USDT"}],
        "background_refresh_status": {"status": "ok"},
    }
    service._last_auto_feature_rank_diagnostics = {
        "execution_availability": availability,
    }

    def rank(features, _limit, **_kwargs):
        return SimpleNamespace(
            selected=dict(features),
            diagnostics={
                "selected": len(features),
                "analysis_only_selected_symbols": [],
            },
        )

    service.entry_feature_ranker = SimpleNamespace(rank=rank)
    features = {"BTC/USDT": object(), "ETH/USDT": object()}

    assert service._rank_auto_feature_vectors(features, 2) == features
    diagnostics = service._last_auto_feature_rank_diagnostics
    assert diagnostics["execution_availability"] == availability
    assert diagnostics["execution_availability"] is not availability

    service._last_auto_feature_rank_diagnostics = {}
    service._rank_auto_feature_vectors(features, 2)
    assert "execution_availability" not in service._last_auto_feature_rank_diagnostics


def test_market_analysis_value_selection_populates_runtime_budget_diagnostics() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    service.entry_feature_ranker = SimpleNamespace(
        feature_opportunity_score=lambda feature: float(feature.score)
    )
    service.market_analysis_selector = trading_service.MarketAnalysisSelectionPolicy(
        normalize_symbol=service._normalize_position_symbol,
        advantage_scorer=lambda feature: float(feature.score),
        params=trading_service.MARKET_ANALYSIS_SELECTION_PARAMS,
    )
    service.market_analysis_selector.history_loaded = True
    analysis_budget: dict[str, Any] = {}

    selected = service._select_market_analysis_candidates(
        {
            "BTC/USDT": SimpleNamespace(score=10.0),
            "ETH/USDT": SimpleNamespace(score=9.0),
            "SOL/USDT": SimpleNamespace(score=8.0),
        },
        2,
        analysis_budget_context=analysis_budget,
    )

    assert list(selected) == ["BTC/USDT", "ETH/USDT"]
    diagnostics = analysis_budget["market_analysis_selection"]
    assert diagnostics["selected_symbols"] == ["BTC/USDT", "ETH/USDT"]
    assert diagnostics["coverage_selected_symbols"] == ["ETH/USDT"]
    assert diagnostics["is_entry_gate"] is False
    assert analysis_budget["recent_market_analysis_dedupe"]["skipped_count"] == 0


def test_market_candidate_funnel_snapshot_is_read_only_and_exposes_rank_dedupe_counts() -> None:
    service = TradingService.__new__(TradingService)
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    service._last_auto_feature_fetch_budget_diagnostics = {
        "read_only": True,
        "is_entry_gate": False,
        "selected_market_feature_fetch_count": 48,
    }
    service._last_auto_feature_rank_diagnostics = {
        "candidates": 4,
        "tradable_candidates": 2,
        "secondary_candidates": 1,
        "filtered_out_candidates": 1,
        "rank_underfilled": False,
        "rank_underfill_reason": "",
        "fallback_filtered_fill_count": 1,
        "fallback_filtered_fill_policy": {
            "read_only": True,
            "is_entry_gate": False,
            "applied": True,
            "symbols": ["NEAR/USDT"],
        },
        "filtered_out_reason_counts": [{"reason": "analysis_volume_ratio_below_floor", "count": 1}],
        "symbols": [{"symbol": "BTC/USDT", "score": 80.0}],
        "ranked_symbol_sample": [
            {
                "symbol": "BTC/USDT",
                "selected": True,
                "non_selected_reason": "selected_for_market_analysis",
            },
            {
                "symbol": "ETH/USDT",
                "selected": False,
                "non_selected_reason": "outside_market_symbol_budget",
            },
        ],
        "filtered_symbol_sample": [
            {
                "symbol": "THIN/USDT",
                "selected": False,
                "non_selected_reason": "feature_filter_rejected",
            },
        ],
    }
    skipped = SimpleNamespace(skipped=[SimpleNamespace(symbol="OLD/USDT")])
    empty_filter = SimpleNamespace(skipped=[])
    analysis_budget = {
        "risk_level": "low",
        "market_symbol_limit": 2,
        "position_max_groups": 3,
        "budget_source": "config",
        "market_limit_policy": "position_first_low_risk",
        "configured_market_symbol_limit": 12,
        "position_group_count": 1,
        "target_position_groups": 3,
        "roster_underfilled": True,
        "market_limit_diagnostics": {
            "read_only": True,
            "selected_market_symbol_limit": 2,
        },
        "reason": "position_first_low_risk",
        "recent_market_analysis_dedupe": {
            "skipped_count": 1,
            "skipped_symbols": ["ETH/USDT"],
        },
        "market_analysis_selection": {
            "version": "2026-07-21.marginal-market-analysis-value.v1",
            "read_only": True,
            "is_entry_gate": False,
            "candidate_count": 4,
            "selected_count": 1,
            "selected_symbols": ["BTC/USDT"],
            "selected": [{"symbol": "BTC/USDT", "execution_verified": True}],
        },
        "market_deferred_rotation": {
            "read_only": True,
            "is_entry_gate": False,
            "applied": True,
            "start_symbol": "ETH/USDT",
        },
    }

    funnel = service._market_candidate_funnel_snapshot(
        scan_symbols=["BTC/USDT", "ETH/USDT", "SOL/USDT"],
        open_position_filter=empty_filter,
        unclaimed_filter=skipped,
        fetch_symbols=["BTC/USDT", "ETH/USDT", "SOL/USDT"],
        feature_fetch_budget_diagnostics={
            "read_only": True,
            "is_entry_gate": False,
            "selected_market_feature_fetch_count": 48,
        },
        feature_vectors={"BTC/USDT": object(), "ETH/USDT": object()},
        invalid_symbols=["SOL/USDT"],
        market_feature_vectors_before_rank={
            "BTC/USDT": object(),
            "ETH/USDT": object(),
            "SOL/USDT": object(),
        },
        market_feature_vectors_after_rank={"BTC/USDT": object(), "ETH/USDT": object()},
        market_feature_vectors_after_dedupe={"BTC/USDT": object()},
        rank_diagnostics=service._last_auto_feature_rank_diagnostics,
        analysis_budget_context=analysis_budget,
        market_symbol_budget=2,
        run_market_analysis=True,
        analysis_scope="market",
    )
    decision = _decision(Action.HOLD)
    service._attach_market_candidate_funnel(decision, funnel)

    assert funnel["read_only"] is True
    assert funnel["is_entry_gate"] is False
    assert funnel["execution_verified_at_final_selection_symbols"] == ["BTC/USDT"]
    assert funnel["analysis_scope"] == "market"
    assert funnel["scan_symbol_count"] == 3
    assert funnel["feature_fetch_budget"]["selected_market_feature_fetch_count"] == 48
    assert funnel["feature_valid_count"] == 2
    assert funnel["feature_fetch_budget"]["selected_market_feature_fetch_count"] == 48
    assert funnel["feature_fetch_budget"]["is_entry_gate"] is False
    assert funnel["feature_invalid_count"] == 1
    assert funnel["market_feature_before_rank_count"] == 3
    assert funnel["rank_selected_count"] == 2
    assert funnel["rank_tradable_candidates"] == 2
    assert funnel["rank_filtered_out_candidates"] == 1
    assert funnel["rank_filtered_out_reason_counts"][0]["reason"] == (
        "analysis_volume_ratio_below_floor"
    )
    assert funnel["rank_underfilled"] is False
    assert funnel["rank_underfill_reason"] == ""
    assert "rank_fallback_filtered_fill_count" not in funnel
    assert "rank_fallback_filtered_fill_policy" not in funnel
    assert funnel["ranked_symbol_sample"][1]["non_selected_reason"] == (
        "outside_market_symbol_budget"
    )
    assert funnel["filtered_symbol_sample"][0]["non_selected_reason"] == ("feature_filter_rejected")
    assert funnel["recent_analysis_dedupe_count"] == 1
    assert funnel["market_analysis_selection"]["candidate_count"] == 4
    assert funnel["market_analysis_selection"]["is_entry_gate"] is False
    assert funnel["market_deferred_rotation"]["read_only"] is True
    assert funnel["market_deferred_rotation"]["is_entry_gate"] is False
    assert funnel["market_deferred_rotation"]["applied"] is True
    assert funnel["market_deferred_rotation"]["start_symbol"] == "ETH/USDT"
    assert funnel["market_analysis_deferred"]["deferred_count"] == 0
    assert funnel["market_feature_after_dedupe_count"] == 1
    assert funnel["analysis_budget"]["market_limit_policy"] == "position_first_low_risk"
    assert funnel["analysis_budget"]["configured_market_symbol_limit"] == 12
    assert funnel["analysis_budget"]["position_group_count"] == 1
    assert funnel["analysis_budget"]["target_position_groups"] == 3
    assert funnel["analysis_budget"]["roster_underfilled"] is True
    assert funnel["analysis_budget"]["market_limit_diagnostics"]["read_only"] is True
    assert "threshold" in funnel["diagnostic_boundary"]
    assert decision.raw_response["market_candidate_funnel"] == funnel


def test_market_analysis_only_boundary_persists_round_marker_on_decision() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    decision = _decision(Action.LONG)
    funnel = {
        "round_id": "round-1",
        "analysis_only_selected_symbols": [],
        "execution_availability": {
            "analysis_only_execution_unverified": [
                {"symbol": "BTC/USDT", "reason": "okx_private_entry_instrument_probe_deferred"}
            ],
            "unavailable": [],
        },
        "ranked_symbol_sample": [],
        "rank_top_symbols": [],
    }

    service._attach_market_candidate_funnel(decision, funnel)

    assert decision.raw_response["market_analysis_only"] is True
    assert decision.raw_response["market_analysis_only_contract"] == {
        "selected_for_market_analysis": True,
        "entry_permission": False,
        "reason": "okx_private_entry_instrument_probe_deferred",
        "execution_candidate_state": "analysis_only_execution_unverified",
        "round_id": "round-1",
    }


def test_market_analysis_only_marker_prefers_execution_state_over_generic_selection() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    marker = service._market_analysis_only_marker(
        {
            "analysis_only_selected_symbols": ["BTC/USDT"],
            "execution_availability": {
                "analysis_only_execution_unverified": [
                    {
                        "symbol": "BTC/USDT",
                        "reason": "okx_private_entry_instrument_probe_deferred",
                    }
                ],
                "unavailable": [],
            },
        },
        "BTC/USDT",
    )

    assert marker == {
        "reason": "okx_private_entry_instrument_probe_deferred",
        "state": "analysis_only_execution_unverified",
    }


def test_verified_ranker_observation_marker_retains_execution_verification() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    marker = service._market_analysis_only_marker(
        {
            "analysis_only_selected_symbols": ["BTC/USDT"],
            "execution_availability": {"unavailable": []},
            "ranked_symbol_sample": [
                {
                    "symbol": "BTC/USDT",
                    "selection_tier": "analysis_only_fill",
                    "analysis_only": True,
                    "execution_candidate_state": "execution_verified",
                }
            ],
        },
        "BTC/USDT",
    )

    assert marker == {
        "reason": "ranker_analysis_only_fill",
        "state": "execution_verified",
    }


def test_market_deferred_rotation_starts_from_skipped_symbol() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service.market_analysis_defer_tracker.defer_many(
        ["SOL/USDT", "XRP/USDT"],
        "round_budget",
    )
    analysis_budget = {}

    rotated = service._rotate_market_feature_vectors_for_deferred_coverage(
        {
            "BTC/USDT": "btc",
            "ETH/USDT": "eth",
            "SOL/USDT": "sol",
            "XRP/USDT": "xrp",
        },
        analysis_budget_context=analysis_budget,
    )

    assert list(rotated) == ["SOL/USDT", "XRP/USDT", "BTC/USDT", "ETH/USDT"]
    rotation = analysis_budget["market_deferred_rotation"]
    assert rotation["read_only"] is True
    assert rotation["is_entry_gate"] is False
    assert rotation["applied"] is True
    assert rotation["start_symbol"] == "SOL/USDT"
    assert "thresholds" in rotation["reason"]
    assert "risk gates" in rotation["reason"]


def test_market_deferred_rotation_keeps_overdue_coverage_ahead_of_queue() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service.market_analysis_defer_tracker.defer_many(
        ["LINK/USDT", "IRYS/USDT", "SPK/USDT", "UP/USDT"],
        "scheduled",
    )
    analysis_budget = {
        "market_analysis_selection": {
            "coverage_overdue_symbols": ["SPK/USDT", "UP/USDT"],
        }
    }

    rotated = service._rotate_market_feature_vectors_for_deferred_coverage(
        {
            "LINK/USDT": "link",
            "IRYS/USDT": "irys",
            "SPK/USDT": "spk",
            "UP/USDT": "up",
        },
        analysis_budget_context=analysis_budget,
    )

    assert list(rotated) == ["SPK/USDT", "UP/USDT", "LINK/USDT", "IRYS/USDT"]
    rotation = analysis_budget["market_deferred_rotation"]
    assert rotation["coverage_overdue_symbols"] == ["SPK/USDT", "UP/USDT"]


def test_market_deferred_rotation_keeps_order_when_no_match() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service.market_analysis_defer_tracker.defer("DOGE/USDT", "round_budget")
    analysis_budget = {}

    rotated = service._rotate_market_feature_vectors_for_deferred_coverage(
        {
            "BTC/USDT": "btc",
            "ETH/USDT": "eth",
        },
        analysis_budget_context=analysis_budget,
    )

    assert list(rotated) == ["BTC/USDT", "ETH/USDT"]
    rotation = analysis_budget["market_deferred_rotation"]
    assert rotation["read_only"] is True
    assert rotation["is_entry_gate"] is False
    assert rotation["applied"] is False
    assert rotation["reason"] == "deferred symbols no longer match current shortlist"


def test_market_deferred_symbols_are_deduped_and_completed() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )

    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service.market_analysis_defer_tracker.defer_many(
        ["BTC/USDT", "BTC/USDT", "", "ETH/USDT"],
        "round_budget",
    )
    assert service.market_analysis_defer_tracker.ordered_symbols() == [
        "BTC/USDT",
        "ETH/USDT",
    ]

    service.market_analysis_defer_tracker.complete("BTC/USDT")
    assert service.market_analysis_defer_tracker.ordered_symbols() == ["ETH/USDT"]


def test_market_deferred_resolution_keeps_unfinished_and_clears_ineligible() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service.market_analysis_defer_tracker.defer_many(
        ["BTC/USDT", "ETH/USDT", "SOL/USDT"],
        "feature_unavailable",
    )

    service._complete_resolved_market_candidates(
        ["BTC/USDT", "ETH/USDT", "SOL/USDT"],
        ["BTC/USDT"],
        {"ETH/USDT"},
    )

    assert service.market_analysis_defer_tracker.ordered_symbols() == [
        "BTC/USDT",
        "ETH/USDT",
    ]


def test_market_hydration_unavailable_symbols_extracts_names_from_diagnostics() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)

    symbols = service._market_hydration_unavailable_symbols(
        {
            "unavailable_symbols": [
                {"symbol": "BTC/USDT", "reason": "refresh_timeout"},
                {"symbol": "BTC-USDT-SWAP", "reason": "duplicate"},
                {"symbol": "ETH/USDT", "reason": "indicator_missing"},
                {},
            ]
        }
    )

    assert symbols == ["BTC/USDT", "ETH/USDT"]


def test_market_hydration_pending_is_not_treated_as_analysis_unavailable() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)

    diagnostics = {
        "unavailable_symbols": [
            {
                "symbol": "LTC/USDT",
                "reason": "background_indicator_prewarm_pending",
                "source": "background_prewarm_pending",
            },
            {
                "symbol": "XLM/USDT",
                "reason": "prewarmed_feature_refresh_timeout",
                "source": "unavailable",
            },
        ]
    }

    assert service._market_hydration_pending_symbols(diagnostics) == ["LTC/USDT"]
    assert service._market_hydration_unavailable_symbols(diagnostics) == ["XLM/USDT"]


def test_market_coverage_summary_is_not_evaluable_while_monitoring_is_paused() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )

    paused = service._market_defer_snapshot(monitoring_active=False)
    active_without_selection = service._market_defer_snapshot(monitoring_active=True)
    service._last_market_analysis_selection_diagnostics = {
        "generated_at": datetime.now(UTC).isoformat(),
        "candidate_count": 3,
        "coverage_target_seconds": 30 * 60,
        "coverage_due_symbols": [],
        "coverage_due_resolved_count": 0,
        "coverage_due_resolved_symbols": [],
    }
    active = service._market_defer_snapshot(monitoring_active=True)

    assert paused["pending_coverage_window_met"] is True
    assert paused["coverage_window_evaluable"] is False
    assert paused["coverage_window_met"] is None
    assert active_without_selection["candidate_coverage_evidence_available"] is False
    assert active_without_selection["coverage_window_evaluable"] is False
    assert active_without_selection["coverage_window_met"] is None
    assert active["coverage_window_evaluable"] is True
    assert active["coverage_window_met"] is True


def test_successful_market_analysis_resolves_due_candidate_before_coverage_snapshot() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service.market_analysis_selector = SimpleNamespace(remember=lambda *_args, **_kwargs: None)
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service._last_market_analysis_selection_diagnostics = {
        "generated_at": datetime.now(UTC).isoformat(),
        "candidate_count": 2,
        "coverage_target_seconds": 30 * 60,
        "coverage_due_candidate_count": 2,
        "coverage_due_symbols": ["BTC/USDT", "ETH/USDT"],
            "coverage_overdue_candidate_count": 1,
            "coverage_overdue_symbols": ["ETH/USDT"],
            "coverage_due_never_analyzed_count": 1,
            "coverage_due_never_analyzed_symbols": ["BTC/USDT"],
        "coverage_due_unselected_count": 1,
        "coverage_due_unselected_symbols": ["ETH/USDT"],
        "coverage_due_resolved_count": 0,
        "coverage_due_resolved_symbols": [],
        "never_analyzed_candidate_count": 1,
        "selected": [
            {
                "symbol": "BTC/USDT",
                "coverage_due": True,
                "never_analyzed": True,
            }
        ],
        "candidate_sample": [],
    }

    service._remember_market_analysis_observation("BTC-USDT-SWAP", {})
    snapshot = service._market_defer_snapshot(monitoring_active=True)

    diagnostics = service._last_market_analysis_selection_diagnostics
    assert diagnostics["coverage_due_symbols"] == ["ETH/USDT"]
    assert diagnostics["coverage_due_candidate_count"] == 1
    assert diagnostics["coverage_due_resolved_symbols"] == ["BTC-USDT-SWAP"]
    assert diagnostics["never_analyzed_candidate_count"] == 0
    assert diagnostics["selected"][0]["recent"] is True
    assert diagnostics["selected"][0]["selection_status"] == "completed_this_round"
    assert snapshot["coverage_due_symbols"] == ["ETH/USDT"]
    assert snapshot["coverage_window_met"] is False


def test_execution_unavailable_due_symbols_do_not_block_market_coverage() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service._get_model_execution_mode = lambda _name: "paper"
    service._unavailable_entry_symbols_by_mode = {
        "paper": {
            "PONS/USDT": {
                "available": False,
                "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
            },
            "BAT/USDT": {
                "available": False,
                "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
            },
        },
        "live": {},
    }
    service.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
        normalize_symbol=service._normalize_position_symbol,
    )
    service._last_market_analysis_selection_diagnostics = {
        "generated_at": datetime.now(UTC).isoformat(),
        "candidate_count": 3,
        "coverage_target_seconds": 30 * 60,
        "coverage_due_symbols": ["PONS/USDT", "BAT/USDT"],
        "coverage_overdue_symbols": ["PONS/USDT", "BAT/USDT"],
        "coverage_due_never_analyzed_symbols": [],
    }

    snapshot = service._market_defer_snapshot(monitoring_active=True)

    assert snapshot["coverage_overdue_count"] == 0
    assert snapshot["coverage_overdue_symbols"] == []
    assert snapshot["coverage_due_count"] == 0
    assert snapshot["coverage_due_execution_unavailable_count"] == 2
    assert snapshot["coverage_due_execution_unavailable_symbols"] == [
        "PONS/USDT",
        "BAT/USDT",
    ]
    assert snapshot["coverage_window_met"] is True


@pytest.mark.asyncio
async def test_market_entry_pipeline_handoff_keeps_symbol_claim_without_blocking_round() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = TradingService._normalize_position_symbol.__get__(
        service,
        TradingService,
    )
    service._analysis_symbol_lock = asyncio.Lock()
    service._active_analysis_symbols = {service._normalize_position_symbol("ZIL/USDT")}
    service._market_entry_pipeline_tasks = {}
    service._market_entry_pipeline_semaphore = asyncio.Semaphore(
        trading_service.MARKET_ENTRY_PIPELINE_MAX_CONCURRENCY
    )
    service._recent_decisions = []
    service._recent_executions = []
    pipeline_started = asyncio.Event()
    release_pipeline = asyncio.Event()
    pending_ids: list[int] = []
    ensured_ids: list[int] = []
    published: list[dict[str, Any]] = []

    async def mark_pending(decision_id: int, _reason: str) -> None:
        pending_ids.append(decision_id)

    async def run_pipeline(**kwargs: Any) -> None:
        pipeline_started.set()
        await release_pipeline.wait()
        kwargs["results"]["decisions"].append(
            {
                "model": kwargs["model_name"],
                "symbol": kwargs["symbol"],
                "execution_status": "rejected",
            }
        )

    async def publish(results: dict[str, Any]) -> None:
        published.append(results)

    async def ensure(decision_id: int, *_args: Any, **_kwargs: Any) -> None:
        ensured_ids.append(decision_id)

    service._mark_decision_pending_execution = mark_pending
    service._run_market_entry_pipeline = run_pipeline
    service._publish_dashboard_update = publish
    service.decision_final_state_ensurer = SimpleNamespace(ensure=ensure)

    scheduled = service._schedule_market_entry_pipeline(
        symbol="ZIL/USDT",
        model_name="ensemble_trader",
        decision=_decision(Action.LONG),
        decision_db_id=122269,
        model_mode="paper",
        feature_vector=SimpleNamespace(symbol="ZIL/USDT"),
        open_positions=[],
        staged_entry_counts={},
        strategy_mode_context={},
        market_regime_context={},
        new_pair_pause_reason=None,
    )

    assert scheduled is True
    await asyncio.wait_for(pipeline_started.wait(), timeout=0.2)
    task = service._market_entry_pipeline_tasks["ZIL/USDT"]
    assert task.done() is False
    assert pending_ids == [122269]
    assert "ZIL/USDT" in service._active_analysis_symbols

    release_pipeline.set()
    await asyncio.wait_for(task, timeout=0.2)

    assert service._market_entry_pipeline_tasks == {}
    assert "ZIL/USDT" not in service._active_analysis_symbols
    assert ensured_ids == [122269]
    assert service._recent_decisions[-1]["symbol"] == "ZIL/USDT"
    assert service._market_entry_pipeline_snapshot() == {
        "active_count": 0,
        "active_symbols": [],
        "queue_timeout_seconds": trading_service.MARKET_ENTRY_PIPELINE_QUEUE_TIMEOUT_SECONDS,
        "single_flight": False,
        "max_concurrency": trading_service.MARKET_ENTRY_PIPELINE_MAX_CONCURRENCY,
        "stage": "idle",
        "stage_updated_at": service._market_entry_pipeline_stage_updated_at.isoformat(),
    }
    assert len(published) == 1


@pytest.mark.asyncio
async def test_market_entry_queue_timeout_never_executes_and_next_candidate_can_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trading_service, "MARKET_ENTRY_PIPELINE_QUEUE_TIMEOUT_SECONDS", 0.01)
    service = TradingService.__new__(TradingService)
    service._analysis_symbol_lock = asyncio.Lock()
    service._active_analysis_symbols = {"ZIL/USDT", "ETH/USDT"}
    service._market_entry_pipeline_tasks = {}
    gate = asyncio.Semaphore(1)
    await gate.acquire()
    service._market_entry_pipeline_semaphore = gate
    service._recent_decisions = []
    service._recent_executions = []
    service._mark_decision_pending_execution = AsyncMock()
    service._mark_decision_reason = AsyncMock()
    service._mark_decision_raw_response = AsyncMock()
    service._run_market_entry_pipeline = AsyncMock()
    service._publish_dashboard_update = AsyncMock()
    service.decision_final_state_ensurer = SimpleNamespace(ensure=AsyncMock())

    def append_result(**kwargs: Any) -> None:
        kwargs["results"]["decisions"].append({
            "symbol": kwargs["symbol"],
            "execution_status": kwargs["execution_status"],
            "reason": kwargs["reason"],
        })

    service.market_decision_result_recorder = SimpleNamespace(append_result=append_result)
    common = {
        "model_name": "ensemble_trader",
        "model_mode": "paper",
        "feature_vector": None,
        "open_positions": [],
        "staged_entry_counts": {},
        "strategy_mode_context": {},
        "market_regime_context": {},
        "new_pair_pause_reason": None,
    }
    assert service._schedule_market_entry_pipeline(
        symbol="ZIL/USDT", decision=_decision(Action.LONG), decision_db_id=123,
        **common,
    )
    task = service._market_entry_pipeline_tasks["ZIL/USDT"]
    await asyncio.wait_for(task, timeout=1)

    service._run_market_entry_pipeline.assert_not_awaited()
    service._mark_decision_raw_response.assert_awaited_once()
    assert "本次不提交订单" in service._mark_decision_reason.await_args.args[1]
    assert service._recent_decisions[-1]["execution_status"] == "skipped"
    assert service._market_entry_pipeline_tasks == {}
    assert "ZIL/USDT" not in service._active_analysis_symbols
    assert gate.locked(), "Timed-out candidate must not release another task's permit."

    gate.release()
    assert service._schedule_market_entry_pipeline(
        symbol="ETH/USDT", decision=_decision(Action.LONG), decision_db_id=124,
        **common,
    )
    await asyncio.wait_for(service._market_entry_pipeline_tasks["ETH/USDT"], timeout=1)

    service._run_market_entry_pipeline.assert_awaited_once()
    assert service._run_market_entry_pipeline.await_args.kwargs["decision_db_id"] == 124
    service.decision_final_state_ensurer.ensure.assert_awaited_once()
    assert service._market_entry_pipeline_tasks == {}
    assert "ETH/USDT" not in service._active_analysis_symbols
    assert not gate.locked()


def test_unsubmitted_entry_contract_is_terminal_rejected() -> None:
    service = TradingService.__new__(TradingService)
    decision = _decision(Action.LONG)
    decision.raw_response = {
        "trade_recommendation_contract": {
            "version": "2026-07-22.multidimensional-paper-plan.v2",
            "risk_adjustment": {
                "status": "pending",
                "complete": False,
                "reasons": ["risk_adjustment_pending"],
            },
        }
    }

    raw = service._finalize_unsubmitted_entry_contract(
        decision,
        "paper",
        "queue_timeout",
    )

    risk = raw["trade_recommendation_contract"]["risk_adjustment"]
    assert risk["status"] == "rejected"
    assert risk["reason"] == "queue_timeout"
    assert "risk_adjustment_pending" not in risk["reasons"]


def test_market_budget_clock_includes_pre_ai_round_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 30)

    full_round_started_at = datetime.now(UTC) - timedelta(seconds=60)
    market_ai_started_at = full_round_started_at

    assert service._round_budget_exhausted(full_round_started_at) is True
    assert service._market_ai_budget_exhausted(market_ai_started_at) is True

    progress = service._market_analysis_progress_snapshot(
        symbol="ETH/USDT",
        market_index=0,
        market_total=8,
        round_start=full_round_started_at,
        market_ai_started_at=market_ai_started_at,
    )

    assert progress["budget_clock_scope"] == "full_market_round"
    assert progress["full_round_elapsed_seconds_before_ai"] >= 60.0
    assert (
        progress["round_elapsed_seconds_before_ai"]
        == progress["full_round_elapsed_seconds_before_ai"]
    )
    assert progress["market_ai_elapsed_seconds_before_symbol"] >= 60.0
    assert progress["budget_used_ratio_before_ai"] >= 0.49


def test_market_round_time_budget_tracks_runtime_decision_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 30)

    assert service.market_round_time_budget_seconds() == 27.0
    assert service.market_round_watchdog_seconds() >= 180.0


def test_market_round_time_budget_has_a_scheduler_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 60)

    assert service.market_round_time_budget_seconds(market_symbol_count=8) == 120.0


def test_sparse_market_shortlist_reserves_two_analysis_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 30)

    per_symbol_budget = (
        service.market_symbol_minimum_start_budget_seconds()
        + trading_service.MARKET_SYMBOL_SCHEDULER_OVERHEAD_SECONDS
    )

    assert service.market_round_time_budget_seconds(market_symbol_count=1) == pytest.approx(
        min(per_symbol_budget * 2, trading_service.MARKET_ROUND_SCHEDULER_MAX_SECONDS)
    )


def test_market_ai_budget_reason_distinguishes_reserve_deferral_from_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 30)

    budget_seconds = service.market_round_time_budget_seconds(market_symbol_count=3)
    reserve_seconds = service.market_symbol_start_reserve_seconds(market_symbol_count=3)
    reserve_defer_started_at = datetime.now(UTC) - timedelta(
        seconds=budget_seconds - reserve_seconds + 1.0
    )
    exhausted_started_at = datetime.now(UTC) - timedelta(seconds=budget_seconds + 1.0)

    assert (
        service._market_ai_budget_defer_reason(
            reserve_defer_started_at,
            market_symbol_count=3,
        )
        == "next_symbol_start_reserve"
    )
    assert (
        service._market_ai_budget_defer_reason(
            exhausted_started_at,
            market_symbol_count=3,
        )
        == "time_budget_exhausted"
    )


def test_market_ai_first_symbol_uses_the_same_start_reserve_policy() -> None:
    source = inspect.getsource(TradingService.run_once)

    assert "if market_index > 0 and budget_defer_reason is not None:" not in source
    assert "if budget_defer_reason is not None:" in source


def test_starting_analysis_round_does_not_preempt_isolated_training_processes() -> None:
    service = TradingService.__new__(TradingService)
    service._active_training_processes = set()

    class FakeProcess:
        returncode = None

    process = FakeProcess()
    service._active_training_processes.add(process)
    service._analysis_runtime = {
        "market": trading_service._AnalysisRuntimeState(),
        "position": trading_service._AnalysisRuntimeState(),
        "full": trading_service._AnalysisRuntimeState(),
    }
    service._start_runtime_round("market", datetime.now(UTC))

    assert process in service._active_training_processes


@pytest.mark.asyncio
async def test_auto_training_waits_for_startup_grace_before_first_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._start_time = datetime.now(UTC)
    service._analysis_runtime = {}
    service._active_analysis_symbols = set()
    service._market_entry_pipeline_semaphore = None
    service._active_training_processes = set()
    started = asyncio.Event()

    async def fake_ml_step() -> dict[str, Any]:
        started.set()
        return {"trained": False, "reason": "not_due"}

    service._run_local_ml_training_subprocess = fake_ml_step  # type: ignore[method-assign]
    service.train_local_ai_tools = fake_ml_step  # type: ignore[method-assign]
    monkeypatch.setattr(model_training_coordinator, "TRAINING_STARTUP_GRACE_SECONDS", 0.02)

    task = asyncio.create_task(service._ml_auto_train_loop())
    await asyncio.sleep(0)
    assert started.is_set() is False
    await asyncio.wait_for(started.wait(), timeout=0.2)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert started.is_set()


def test_auto_training_busy_deferral_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    started_at = datetime(2026, 8, 15, 1, 0, tzinfo=UTC)
    service._analysis_runtime = {
        "market": trading_service._AnalysisRuntimeState(last_started_at=started_at),
    }
    service._active_analysis_symbols = set()
    service._market_entry_pipeline_semaphore = None

    assert service._auto_training_should_defer(now=started_at) is True
    assert (
        service._auto_training_should_defer(
            now=started_at
            + timedelta(seconds=trading_service.TRAINING_MAX_BUSY_DEFERRAL_SECONDS - 1)
        )
        is True
    )
    assert (
        service._auto_training_should_defer(
            now=started_at
            + timedelta(seconds=trading_service.TRAINING_MAX_BUSY_DEFERRAL_SECONDS)
        )
        is False
    )


@pytest.mark.asyncio
async def test_auto_training_busy_retry_does_not_sleep_full_training_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._running = True
    service._start_time = None
    service._analysis_runtime = {
        "market": trading_service._AnalysisRuntimeState(last_started_at=datetime.now(UTC)),
    }
    service._active_analysis_symbols = set()
    service._market_entry_pipeline_semaphore = None
    delays: list[float] = []

    async def stop_after_sleep(delay: float) -> None:
        delays.append(delay)
        service._running = False

    monkeypatch.setattr(trading_service.asyncio, "sleep", stop_after_sleep)

    await service._ml_auto_train_loop()

    assert delays == [trading_service.TRAINING_BUSY_RETRY_SECONDS]


def test_deferred_training_schedulers_keep_heartbeats(monkeypatch: pytest.MonkeyPatch) -> None:
    service = TradingService.__new__(TradingService)
    calls: list[tuple[str, tuple[str, ...]]] = []

    class StateStore:
        def heartbeat(self, *, scheduler_id, model_ids, interval_seconds) -> None:
            _ = interval_seconds
            calls.append((scheduler_id, tuple(model_ids)))

    monkeypatch.setattr(service, "_model_training_state", lambda: StateStore())

    service._heartbeat_deferred_training_schedulers()

    assert [scheduler_id for scheduler_id, _ in calls] == [
        "local_ai_tools_auto_train",
        "local_ml_auto_train",
    ]


def test_market_round_budget_reserves_full_analysis_time_per_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 30)

    minimum_start = service.market_symbol_minimum_start_budget_seconds()
    assert minimum_start == pytest.approx(
        service.market_symbol_context_timeout_seconds()
        + trading_service.MARKET_SYMBOL_ANALYSIS_MIN_SECONDS
        + trading_service.MARKET_MODEL_COMPLETION_RESERVE_SECONDS
    )
    per_symbol_budget = (
        minimum_start + trading_service.MARKET_SYMBOL_SCHEDULER_OVERHEAD_SECONDS
    )
    assert service.market_round_time_budget_seconds(market_symbol_count=2) == pytest.approx(
        min(per_symbol_budget * 2, trading_service.MARKET_ROUND_SCHEDULER_MAX_SECONDS)
    )
    assert service.market_round_time_budget_seconds(market_symbol_count=3) == pytest.approx(
        min(per_symbol_budget * 3, trading_service.MARKET_ROUND_SCHEDULER_MAX_SECONDS)
    )
    assert service.market_symbol_start_reserve_seconds(market_symbol_count=3) == pytest.approx(
        minimum_start
    )


def test_market_symbol_analysis_timeout_is_capped_by_remaining_round_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 30)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "get_fixed_ai_models",
        lambda _self, include_empty=True: [
            {"name": name, "model": "generic-cloud-model", "enabled": True}
            for name in (
                "trend_expert",
                "momentum_expert",
                "sentiment_expert",
                "position_expert",
                "risk_expert",
            )
        ],
    )

    shared = service.market_symbol_analysis_timeout_seconds(
        remaining_round_seconds=1000.0,
        remaining_symbol_count=5,
    )
    last = service.market_symbol_analysis_timeout_seconds(
        remaining_round_seconds=30.0,
        remaining_symbol_count=1,
    )
    after_soft_deadline = service.market_symbol_analysis_timeout_seconds(
        remaining_round_seconds=0.0,
        remaining_symbol_count=1,
    )

    assert shared == service.market_model_inference_timeout_seconds()
    assert last == pytest.approx(27.0)
    assert after_soft_deadline == 0.0
    # The target Qwen3.8-27B route is intentionally bounded to one batch call
    # plus the decision stage; it must not inherit the retired multi-expert
    # retry window.
    assert shared < 40.0


def test_market_model_start_defers_after_context_depletes_viable_window() -> None:
    service = TradingService.__new__(TradingService)

    depleted_timeout = service.market_symbol_analysis_timeout_seconds(
        remaining_round_seconds=5.781,
        remaining_symbol_count=2,
    )

    assert depleted_timeout == pytest.approx(2.781)
    assert (
        service.market_symbol_model_start_defer_reason(depleted_timeout)
        == "model_start_budget_insufficient"
    )
    assert (
        service.market_symbol_model_start_defer_reason(
            trading_service.MARKET_SYMBOL_ANALYSIS_MIN_SECONDS
        )
        is None
    )
    assert service.market_symbol_model_start_defer_reason(0.0) == "time_budget_exhausted"
    assert "market_symbol_model_start_defer_reason" in inspect.getsource(
        TradingService.run_once
    )


def test_market_symbol_context_and_model_budgets_are_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "local_ai_tools_timeout_seconds", 8.0)
    monkeypatch.setattr(trading_service.settings, "ai_batch_expert_timeout_seconds", 35.0)
    monkeypatch.setattr(trading_service.settings, "ai_expert_timeout_seconds", 30.0)
    monkeypatch.setattr(trading_service.settings, "ai_decision_maker_timeout_seconds", 20.0)
    monkeypatch.setattr(trading_service.settings, "ai_llm_concurrency", 2)
    monkeypatch.setattr(trading_service.settings, "trading_mode", "paper")
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "get_fixed_ai_models",
        lambda _self, include_empty=True: [
            {"name": name, "model": "generic-cloud-model", "enabled": True}
            for name in (
                "trend_expert",
                "momentum_expert",
                "sentiment_expert",
                "position_expert",
                "risk_expert",
            )
        ],
    )

    assert service.market_symbol_context_timeout_seconds() == pytest.approx(10.25)
    assert service.market_model_inference_timeout_seconds() == pytest.approx(50.0)
    assert service.market_symbol_total_budget_seconds() == pytest.approx(60.25)


@pytest.mark.asyncio
async def test_market_quant_sources_start_concurrently_without_cross_source_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    local_tools_started = asyncio.Event()

    async def memory_context(_symbol: str) -> dict[str, Any]:
        return {"memory_feedback": {"status": "ok"}}

    async def local_ml_context(
        _fv: Any,
        *,
        lock_wait_seconds: float,
        remaining_seconds_at_start: float,
        timings: list[dict[str, Any]],
    ) -> dict[str, Any]:
        del lock_wait_seconds, remaining_seconds_at_start, timings
        await asyncio.wait_for(local_tools_started.wait(), timeout=0.5)
        return {"available": True, "source": "local_ml"}

    async def local_tools_context(
        _fv: Any,
        ml_signal: dict[str, Any] | None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        assert ml_signal is None
        local_tools_started.set()
        return {"status": "completed", "source": "local_ai_tools"}

    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "local_ai_tools_timeout_seconds", 8.0)
    monkeypatch.setattr(service, "_memory_context_with_vector_feedback", memory_context)
    monkeypatch.setattr(service, "_market_local_ml_context_value", local_ml_context)
    monkeypatch.setattr(service, "_local_ai_tools_context", local_tools_context)
    now = asyncio.get_running_loop().time()

    memory, local_ml, local_tools = await service._market_independent_quant_contexts(
        symbol="BTC/USDT",
        fv=SimpleNamespace(symbol="BTC/USDT"),
        open_positions=[],
        context_deadline_monotonic=now + 2.0,
        market_ai_deadline_monotonic=now + 10.0,
        timings=[],
    )

    assert memory["memory_feedback"]["status"] == "ok"
    assert local_ml["source"] == "local_ml"
    assert local_tools["source"] == "local_ai_tools"


def test_market_model_budget_covers_live_batch_failure_and_independent_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "ai_batch_experts_enabled", True)
    monkeypatch.setattr(trading_service.settings, "ai_batch_expert_timeout_seconds", 35.0)
    monkeypatch.setattr(trading_service.settings, "ai_expert_timeout_seconds", 30.0)
    monkeypatch.setattr(trading_service.settings, "ai_decision_maker_timeout_seconds", 20.0)
    monkeypatch.setattr(trading_service.settings, "ai_llm_concurrency", 2)
    monkeypatch.setattr(trading_service.settings, "trading_mode", "live")
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "get_fixed_ai_models",
        lambda _self, include_empty=True: [
            {"name": name, "model": "generic-cloud-model", "enabled": True}
            for name in (
                "trend_expert",
                "momentum_expert",
                "sentiment_expert",
                "position_expert",
                "risk_expert",
            )
        ],
    )

    assert service._independent_expert_window_seconds() == pytest.approx(90.0)
    assert service.market_model_inference_timeout_seconds() == pytest.approx(50.0)


@pytest.mark.parametrize("target_timeout", [24.0, 26.0, 30.0])
def test_target_qwen_market_budget_has_no_unused_model_windows(
    monkeypatch, target_timeout: float,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "ai_batch_experts_enabled", True)
    monkeypatch.setattr(trading_service.settings, "ai_batch_expert_timeout_seconds", 35.0)
    monkeypatch.setattr(trading_service.settings, "ai_target_qwen_timeout_seconds", target_timeout)
    monkeypatch.setattr(trading_service.settings, "ai_expert_timeout_seconds", 30.0)
    monkeypatch.setattr(trading_service.settings, "ai_decision_maker_timeout_seconds", 20.0)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "get_fixed_ai_models",
        lambda _self, include_empty=True: [
            {"name": name, "model": "Qwen3.8-27B", "enabled": True}
            for name in (
                "trend_expert",
                "momentum_expert",
                "sentiment_expert",
                "position_expert",
                "risk_expert",
            )
        ],
    )

    assert service._target_qwen_single_call_route() is True
    assert service._independent_expert_window_seconds() == 0.0
    assert service.market_model_inference_timeout_seconds() == pytest.approx(
        PHASE3_TARGET_CALLER_TIMEOUT_SECONDS
        + trading_service.MARKET_MODEL_COMPLETION_RESERVE_SECONDS
    )


def test_market_symbol_timeout_is_persistable_non_trading_hold() -> None:
    feature = SimpleNamespace(
        symbol="BTC/USDT",
        to_dict=lambda: {"symbol": "BTC/USDT", "current_price": 100.0},
    )

    decision = TradingService._market_analysis_timeout_hold(
        feature,
        timeout_seconds=9.5,
        market_context_timings=[{"stage": "ensemble_decision", "status": "timeout"}],
        attempted_experts=["trend_expert", "risk_expert"],
    )

    assert decision.action == Action.HOLD
    assert decision.position_size_pct == 0.0
    assert decision.raw_response["market_model_timeout"]["isolated_to_symbol"] is True
    assert decision.raw_response["market_model_timeout"]["production_permission"] is False
    assert decision.raw_response["market_model_timeout"]["expert_coordination_started"] is True
    assert decision.raw_response["attempted_experts"] == ["trend_expert", "risk_expert"]
    assert len(decision.raw_response["expert_failures"]) == 2
    quality = decision.raw_response["analysis_quality_contract"]
    assert quality["analysis_complete"] is False
    assert quality["decision_eligible"] is False
    assert quality["attempted_expert_count"] == 2
    assert quality["successful_expert_count"] == 0
    assert quality["status_counts"]["timeout"] == 2
    assert quality["reason_code"] == "model_timeout"
    assert TradingService._is_market_analysis_timeout_hold(decision) is True
    assert TradingService._is_market_analysis_timeout_hold(_decision(Action.HOLD)) is False


def test_market_selection_history_excludes_persisted_timeout_holds() -> None:
    timeout_raw = {
        "market_model_timeout": {
            "isolated_to_symbol": True,
            "retry_later": True,
        }
    }

    assert TradingService._persisted_market_analysis_completed("正常分析完成", {}) is True
    assert TradingService._persisted_market_analysis_completed("模型返回缺失", timeout_raw) is False
    assert (
        TradingService._persisted_market_analysis_completed(
            "本次候选的模型分析超过独立时间上限，已记录为观望并交给后续轮次重试",
            {},
        )
        is False
    )


@pytest.mark.asyncio
async def test_market_selection_history_projects_only_small_selection_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    remembered: list[tuple[str, dict[str, Any], datetime]] = []
    selected_column_keys: list[str] = []
    compiled_queries: list[str] = []

    class Policy:
        history_loaded = False

        def remember(
            self,
            symbol: str,
            feature: dict[str, Any],
            *,
            observed_at: datetime,
        ) -> None:
            remembered.append((symbol, feature, observed_at))

    policy = Policy()
    service._market_analysis_selector_policy = lambda: policy  # type: ignore[method-assign]
    observed_at = datetime.now(UTC) - timedelta(minutes=3)

    class Result:
        def all(self) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    symbol="BTC/USDT",
                    created_at=observed_at,
                    current_price=100.5,
                    entry_activity_volume_ratio=1.2,
                    adx_14=25.0,
                    returns_5=0.01,
                    volatility_20=0.02,
                )
            ]

    class Session:
        async def execute(self, statement: Any) -> Result:
            selected_column_keys.extend(
                str(column.key) for column in statement.selected_columns
            )
            compiled_queries.append(
                str(statement.compile(compile_kwargs={"literal_binds": True}))
            )
            return Result()

    class SessionContext:
        async def __aenter__(self) -> Session:
            return Session()

        async def __aexit__(self, *_args: Any) -> None:
            return None

    monkeypatch.setattr(trading_service, "get_read_session_ctx", SessionContext)
    monkeypatch.setattr(
        trading_service,
        "mode_manager",
        SimpleNamespace(is_paper=True),
    )

    await service._ensure_market_analysis_selection_history()

    assert "raw_llm_response" not in selected_column_keys
    assert "feature_snapshot" not in selected_column_keys
    assert set(trading_service.MARKET_ANALYSIS_SELECTION_HISTORY_FEATURE_KEYS).issubset(
        selected_column_keys
    )
    assert "ai_decisions.is_paper = true" in compiled_queries[0].lower()
    assert remembered == [
        (
            "BTC/USDT",
            {
                "current_price": 100.5,
                "entry_activity_volume_ratio": 1.2,
                "adx_14": 25.0,
                "returns_5": 0.01,
                "volatility_20": 0.02,
            },
            observed_at,
        )
    ]
    assert policy.history_loaded is True
    assert service._market_analysis_selection_history_mode == "paper"


@pytest.mark.asyncio
async def test_initialize_starts_and_awaits_market_history_prewarm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    prewarm_started = asyncio.Event()
    release_prewarm = asyncio.Event()
    prewarm_finished = asyncio.Event()
    calls: list[str] = []

    class Policy:
        history_loaded = False

    policy = Policy()

    async def ensure_history(*, wait_until_ready: bool = False) -> None:
        assert wait_until_ready is True
        calls.append("prewarm_started")
        prewarm_started.set()
        await release_prewarm.wait()
        policy.history_loaded = True
        service._market_analysis_selection_history_mode = "paper"
        calls.append("prewarm_finished")
        prewarm_finished.set()

    class Models:
        async def initialize_all(self) -> None:
            calls.append("models_started")
            await asyncio.wait_for(prewarm_started.wait(), timeout=0.2)
            release_prewarm.set()

    class Executor:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def initialize(self) -> None:
            calls.append("executor_initialized")

    class CountResult:
        def scalar(self) -> int:
            return 0

    class Session:
        async def execute(self, _statement: Any) -> CountResult:
            return CountResult()

    class SessionContext:
        async def __aenter__(self) -> Session:
            return Session()

        async def __aexit__(self, *_args: Any) -> None:
            return None

    class ExpertMemory:
        async def backfill_trade_reflections(self, mode: str) -> None:
            assert mode == "paper"
            calls.append("expert_memory_backfill")

    async def prime_strategy_context(mode: str) -> None:
        assert mode == "paper"

    subscribed: list[Any] = []
    fake_mode_manager = SimpleNamespace(
        mode=SimpleNamespace(value="paper"),
        is_paper=True,
        subscribe=lambda callback: subscribed.append(callback),
    )
    service.models = Models()
    service._ensure_market_analysis_selection_history = ensure_history  # type: ignore[method-assign]
    service._market_analysis_selector_policy = lambda: policy  # type: ignore[method-assign]
    service._has_live_models = lambda: False  # type: ignore[method-assign]
    service.expert_memory_service = ExpertMemory()
    service._prime_strategy_context_performance_snapshot = prime_strategy_context  # type: ignore[method-assign]
    service._on_mode_changed = object()  # type: ignore[method-assign]

    monkeypatch.setattr(trading_service, "OKXExecutor", Executor)
    monkeypatch.setattr(trading_service, "get_session_ctx", SessionContext)
    monkeypatch.setattr(trading_service, "mode_manager", fake_mode_manager)

    await service.initialize()

    assert prewarm_finished.is_set()
    assert calls.index("prewarm_started") < calls.index("executor_initialized")
    assert calls.index("prewarm_finished") < calls.index("expert_memory_backfill")
    assert subscribed == [service._on_mode_changed]


@pytest.mark.asyncio
async def test_market_selection_history_defers_selection_until_bounded_load_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    query_started = asyncio.Event()
    release_query = asyncio.Event()
    cleanup_finished = asyncio.Event()

    class Policy:
        history_loaded = False

    policy = Policy()
    service._market_analysis_selector_policy = lambda: policy  # type: ignore[method-assign]

    class Session:
        async def execute(self, _statement: Any) -> Any:
            query_started.set()
            await release_query.wait()
            cleanup_finished.set()
            return SimpleNamespace(all=lambda: [])

    class SessionContext:
        async def __aenter__(self) -> Session:
            return Session()

        async def __aexit__(self, *_args: Any) -> None:
            return None

    monkeypatch.setattr(trading_service, "get_read_session_ctx", SessionContext)
    monkeypatch.setattr(
        trading_service,
        "MARKET_ANALYSIS_SELECTION_HISTORY_TIMEOUT_SECONDS",
        0.05,
    )
    started = asyncio.get_running_loop().time()
    await service._ensure_market_analysis_selection_history()
    elapsed = asyncio.get_running_loop().time() - started

    assert elapsed >= 0.04
    assert query_started.is_set()
    assert cleanup_finished.is_set() is False
    assert policy.history_loaded is False

    release_query.set()
    await asyncio.wait_for(cleanup_finished.wait(), timeout=0.2)
    await asyncio.sleep(0)
    assert policy.history_loaded is True


def test_market_symbol_timeout_cooldown_yields_to_other_candidates() -> None:
    service = TradingService.__new__(TradingService)
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._market_timeout_retry_not_before = {}
    now = datetime.now(UTC)
    features = {
        "ETH/USDT": SimpleNamespace(symbol="ETH/USDT"),
        "SOL/USDT": SimpleNamespace(symbol="SOL/USDT"),
    }

    service._mark_market_symbol_timeout_cooldown("ETH/USDT", now=now)
    available, diagnostics = service._filter_market_symbol_timeout_cooldowns(
        features,
        now=now + timedelta(seconds=30),
    )

    assert list(available) == ["SOL/USDT"]
    assert diagnostics["skipped_symbols"] == ["ETH/USDT"]
    assert diagnostics["is_entry_gate"] is False

    available_after_retry, after_retry = service._filter_market_symbol_timeout_cooldowns(
        features,
        now=now
        + timedelta(seconds=trading_service.MARKET_SYMBOL_TIMEOUT_RETRY_COOLDOWN_SECONDS + 1),
    )
    assert list(available_after_retry) == ["ETH/USDT", "SOL/USDT"]
    assert after_retry["skipped_count"] == 0


def test_market_round_time_budget_expands_for_profit_first_quality_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 30)
    strategy_context = {
        "risk_mode": "normal",
        "portfolio_roster": {
            "underfilled": False,
            "gap": 0,
            "current_position_groups": 5,
            "target_position_groups": 5,
            "market_symbol_min": 6,
        },
        "dynamic_position_capacity": {
            "entry_limit": 6,
            "open_group_count": 5,
            "factors": {"rotation_slots": 1},
        },
        "strategy_learning_release_pressure_active": True,
        "profit_first_runtime_feedback": {
            "missed_opportunity_feedback": {
                "entry_bias": "expand_quality_entries",
            },
            "profit_acceptance": {
                "net_pnl": 3.2,
                "profit_factor": 1.28,
            },
        },
    }

    assert (
        service.market_round_time_budget_seconds(
            strategy_context=strategy_context,
            market_symbol_count=8,
        )
        > 27.0
    )

    progress = service._market_analysis_progress_snapshot(
        symbol="BTC/USDT",
        market_index=0,
        market_total=8,
        round_start=datetime.now(UTC) - timedelta(seconds=3),
        market_ai_started_at=datetime.now(UTC) - timedelta(seconds=1),
        strategy_context=strategy_context,
    )

    assert progress["market_round_time_budget_policy"] == "portfolio_roster_underfilled_extension"
    assert (
        progress["market_round_time_budget_seconds"]
        > progress["base_market_round_time_budget_seconds"]
    )


def test_parallel_loop_intervals_are_not_market_throttles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 30)

    assert service.market_loop_interval_seconds() == pytest.approx(30.0)
    assert service.position_loop_interval_seconds() == pytest.approx(30.0)
    assert service.round_start_reconcile_timeout_seconds() == pytest.approx(15.0)
    assert service.okx_authoritative_sync_timeout_seconds() == pytest.approx(45.0)
    assert service.okx_settlement_fact_sync_interval_seconds() == pytest.approx(60.0)
    assert service.market_loop_interval_seconds() <= service.position_loop_interval_seconds()
    # The scan cadence must not start a new round before the previous round's
    # normal budget has elapsed; otherwise slow rounds accumulate and saturate
    # the trading process.
    assert service.market_loop_interval_seconds() >= service.market_round_time_budget_seconds()


def test_paper_runner_has_one_trading_service_initialization_owner() -> None:
    source = (Path(__file__).resolve().parents[1] / "scripts" / "run_paper_trading.py").read_text(
        encoding="utf-8"
    )

    assert "await trading_service.initialize()" not in source
    assert "asyncio.create_task(trading_service.start())" in source


def test_training_subprocess_uses_lower_cpu_priority_on_linux() -> None:
    command = ["/data/bb/app/.venv/bin/python", "scripts/run_local_ml_auto_train.py"]

    lowered = trading_service._low_priority_training_command(
        command,
        platform_name="posix",
        nice_path="/usr/bin/nice",
    )
    unchanged = trading_service._low_priority_training_command(
        command,
        platform_name="nt",
        nice_path="/usr/bin/nice",
    )

    assert lowered == ["/usr/bin/nice", "-n", "10", *command]
    assert unchanged == command


@pytest.mark.asyncio
async def test_stop_cancels_strategy_context_refresh_tasks() -> None:
    service = TradingService.__new__(TradingService)
    release = asyncio.Event()

    async def blocked_refresh() -> None:
        await release.wait()

    performance_task = asyncio.create_task(blocked_refresh())
    learning_task = asyncio.create_task(blocked_refresh())
    service._strategy_context_performance_refresh_task_store = {
        "paper": performance_task
    }
    service._strategy_learning_context_refresh_tasks = {"paper": learning_task}

    await service._stop_strategy_context_background_tasks()

    assert performance_task.cancelled()
    assert learning_task.cancelled()
    assert service._strategy_context_performance_refresh_task_store == {}
    assert service._strategy_learning_context_refresh_tasks == {}


def test_training_subprocess_environment_bounds_native_thread_pools() -> None:
    env = trading_service._training_process_env(
        {
            "PATH": "test",
            "BB_TRAINING_READ_STATEMENT_TIMEOUT_MS": "120000",
            "BB_TRAINING_IDLE_TRANSACTION_TIMEOUT_MS": "180000",
            "DATABASE_POOL_SIZE": "16",
            "DATABASE_MAX_OVERFLOW": "24",
        }
    )

    assert env["PATH"] == "test"
    assert env["BB_TRAINING_MAX_WORKERS"] == "1"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"
    assert env["TORCH_NUM_THREADS"] == "1"
    assert env["MALLOC_ARENA_MAX"] == "2"
    assert env["DATABASE_POOL_SIZE"] == "2"
    assert env["DATABASE_MAX_OVERFLOW"] == "0"
    assert env["DATABASE_SESSION_CONCURRENCY"] == "2"
    assert env["DATABASE_POOL_TIMEOUT_SECONDS"] == "3"
    assert env["BB_TRAINING_READ_STATEMENT_TIMEOUT_MS"] == "30000"
    assert env["BB_TRAINING_IDLE_TRANSACTION_TIMEOUT_MS"] == "15000"


@pytest.mark.asyncio
@pytest.mark.parametrize("analysis_scope", ["market", "position"])
async def test_strategy_mode_uses_cached_learning_without_waiting(
    analysis_scope: str,
) -> None:
    service = TradingService.__new__(TradingService)
    service._strategy_learning_context_cache = {
        "paper": {
            "created_at": datetime.now(UTC),
            "context": {
                "strategy": "cached_strategy",
                "symbol_side_performance": {"obsolete": True},
                "strategy_context_performance": {"status": "expired"},
                "current_production_strategy": {"id": "cached_production_strategy"},
                "account_equity": 200.0,
            },
        }
    }
    service._strategy_learning_context_refresh_tasks = {}
    service._current_strategy_mode_context = {"account_equity": 200.0}
    service._last_strategy_context_account_equity_source = ""
    service._okx_balance_snapshot_cache = {}
    service._safe_float = TradingService._safe_float.__get__(service, TradingService)
    service._json_safe_payload = lambda value: value
    service._safe_set_strategy_context_stage = lambda _stage: None
    service.strategy_learning_perf_timeout_seconds = lambda: 0.01  # type: ignore[method-assign]
    service.strategy_learning_account_timeout_seconds = lambda: 0.01  # type: ignore[method-assign]
    service.strategy_learning_context_wait_timeout_seconds = lambda _scope=None: 0.01  # type: ignore[method-assign]
    service._entry_strategy_mode_context_policy = (  # type: ignore[method-assign]
        lambda: SimpleNamespace(
            build=lambda **_kwargs: {
                "strategy": "baseline",
                "current_production_strategy": {"id": "baseline_production_strategy"},
            }
        )
    )
    service.entry_position_exposure = SimpleNamespace(context=lambda _positions: {})
    service.entry_symbol_universe = SimpleNamespace(open_position_group_count=lambda _positions: 0)
    service.daily_performance_service = SimpleNamespace(state=lambda _mode: _async_value({}))
    service._today_side_performance = lambda _mode: _async_value({})  # type: ignore[method-assign]
    service._multiday_side_performance = lambda _mode: _async_value({})  # type: ignore[method-assign]
    service._recent_symbol_side_performance = lambda _mode: _async_value({})  # type: ignore[method-assign]
    service._recent_model_contribution_performance = lambda _mode: _async_value({})  # type: ignore[method-assign]
    service._strategy_context_account_equity = lambda _mode: _async_value(200.0)  # type: ignore[method-assign]
    calibration = {"execution_mode": "paper", "data_fingerprint": "fresh-fill-costs"}
    service._recent_strategy_context_performance_snapshot = lambda _mode: (
        {"execution_trade_calibration": calibration, "symbol_side_perf": {"current": True}},
        {"status": "fresh"},
    )

    async def unexpected_bounded_context(*_args, **_kwargs):
        raise AssertionError("market/position cached equity must not enter the shared I/O queue")

    service._bounded_strategy_context_value = unexpected_bounded_context  # type: ignore[method-assign]

    refresh_started = asyncio.Event()
    release_refresh = asyncio.Event()

    class SlowLearning:
        async def apply_to_strategy_context(self, **kwargs):
            refresh_started.set()
            await release_refresh.wait()
            return {
                **kwargs["strategy_context"],
                "current_production_strategy": {"id": "fresh_production_strategy"},
            }

    service.strategy_learning_service = SlowLearning()
    service._refresh_dynamic_capacity = (  # type: ignore[method-assign]
        lambda open_positions, strategy_context, market_regime, account_equity: {
            **strategy_context,
            "account_equity": account_equity,
        }
    )

    token = trading_service._analysis_scope_context.set(analysis_scope)
    try:
        result = await service._strategy_mode_context("paper", {}, [])
    finally:
        trading_service._analysis_scope_context.reset(token)

    assert result["current_production_strategy"]["id"] == "cached_production_strategy"
    assert result["strategy_learning_cache_status"] == "stale_background_refresh"
    assert result["execution_mode"] == "paper"
    assert result["execution_trade_calibration"] == calibration
    assert result["symbol_side_performance"] == {"current": True}
    assert result["strategy_context_performance"]["status"] == "fresh"
    assert "paper_training_mode" not in result
    task = service._strategy_learning_context_refresh_tasks.get("paper")
    assert task is not None and not task.done()
    await asyncio.sleep(0)
    assert refresh_started.is_set()
    assert not task.done()
    release_refresh.set()
    await task


def test_decision_snapshot_keeps_governed_strategy_attribution_without_permission() -> None:
    service = TradingService.__new__(TradingService)
    decision = _decision(Action.LONG)
    strategy_context = {
        "scheduler_reason": "highest governed fee-after return LCB",
        "market_regime": {"mode": "trend"},
        "current_production_strategy": {
            "id": "dynamic_fee_after_return_execution",
            "version": "2026-07-15.dynamic-profit-execution.v1",
        },
        "strategy_learning": {
            "scheduler_mode": "governed_dynamic_return",
            "runtime": {"historical_prior_context_enabled": True},
        },
    }

    service._attach_strategy_learning_context(decision, strategy_context)

    snapshot = decision.raw_response["strategy_learning_context"]
    assert snapshot["current_production_strategy"]["id"] == ("dynamic_fee_after_return_execution")
    assert "strategy_profile_id" not in snapshot
    assert "strategy_profile_version" not in snapshot
    assert snapshot["scheduler_reason"] == "highest governed fee-after return LCB"
    assert snapshot["historical_prior_context_enabled"] is True
    assert snapshot["production_permission"] is False
    assert snapshot["advisory_prior_only"] is True


@pytest.mark.asyncio
async def test_strategy_context_io_gate_bounds_shared_history_query_fanout() -> None:
    service = TradingService.__new__(TradingService)
    running = 0
    peak_running = 0
    release = asyncio.Event()
    gate_filled = asyncio.Event()

    async def load_value(value: int) -> int:
        nonlocal running, peak_running
        running += 1
        peak_running = max(peak_running, running)
        if running >= trading_service.STRATEGY_CONTEXT_IO_CONCURRENCY:
            gate_filled.set()
        try:
            await release.wait()
            return value
        finally:
            running -= 1

    tasks = [
        asyncio.create_task(
            service._bounded_strategy_context_value(
                f"context_{index}",
                load_value(index),
                None,
                1.0,
            )
        )
        for index in range(3)
    ]
    await asyncio.wait_for(gate_filled.wait(), timeout=0.2)

    assert peak_running == trading_service.STRATEGY_CONTEXT_IO_CONCURRENCY
    release.set()
    assert await asyncio.gather(*tasks) == [0, 1, 2]


@pytest.mark.asyncio
async def test_continuous_weight_evidence_has_independent_background_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service,
        "STRATEGY_CONTEXT_PERFORMANCE_REFRESH_TIMEOUT_SECONDS",
        0.01,
    )
    monkeypatch.setattr(
        trading_service,
        "CONTINUOUS_MODEL_WEIGHT_EVIDENCE_REFRESH_TIMEOUT_SECONDS",
        0.1,
    )

    async def slow_value() -> str:
        await asyncio.sleep(0.03)
        return "ready"

    regular = await service._refresh_strategy_context_performance_value(
        "model_contribution_perf",
        slow_value,
    )
    continuous = await service._refresh_strategy_context_performance_value(
        "continuous_model_weight_evidence",
        slow_value,
    )

    assert regular[1] is False
    assert regular[3]["status"] == "timeout"
    assert continuous[1] is True
    assert continuous[2] == "ready"


def test_market_round_budget_is_not_used_as_outer_watchdog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 30)
    monkeypatch.setattr(trading_service.settings, "market_analysis_watchdog_seconds", 180)
    monkeypatch.setattr(trading_service.settings, "ai_batch_expert_timeout_seconds", 35.0)
    monkeypatch.setattr(trading_service.settings, "ai_decision_maker_timeout_seconds", 20.0)
    monkeypatch.setattr(trading_service.settings, "local_ai_tools_timeout_seconds", 8.0)

    assert service.market_round_watchdog_seconds() > service.market_round_time_budget_seconds()
    assert service.market_round_watchdog_seconds() == 180.0


def test_market_round_watchdog_does_not_scale_with_long_decision_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 1800)
    monkeypatch.setattr(trading_service.settings, "market_analysis_watchdog_seconds", 180)

    assert service.market_round_watchdog_seconds() == 180.0


def test_position_round_watchdog_follows_position_review_cadence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "refresh_runtime_env",
        lambda _self, force=False: True,
    )
    monkeypatch.setattr(trading_service.settings, "decision_interval_seconds", 30)
    monkeypatch.setattr(trading_service.settings, "position_analysis_watchdog_seconds", 180)
    monkeypatch.setattr(trading_service.settings, "market_analysis_watchdog_seconds", 180)
    monkeypatch.setattr(trading_service.settings, "ai_batch_expert_timeout_seconds", 35.0)
    monkeypatch.setattr(trading_service.settings, "ai_expert_timeout_seconds", 30.0)
    monkeypatch.setattr(trading_service.settings, "ai_decision_maker_timeout_seconds", 20.0)
    monkeypatch.setattr(trading_service.settings, "local_ai_tools_timeout_seconds", 8.0)
    monkeypatch.setattr(trading_service.settings, "ai_llm_concurrency", 2)
    monkeypatch.setattr(trading_service.settings, "trading_mode", "paper")
    monkeypatch.setattr(
        trading_service.settings.__class__,
        "get_fixed_ai_models",
        lambda _self, include_empty=True: [
            {"name": name, "model": "generic-cloud-model", "enabled": True}
            for name in (
                "trend_expert",
                "momentum_expert",
                "sentiment_expert",
                "position_expert",
                "risk_expert",
            )
        ],
    )

    assert service.position_review_stage_timeout_seconds() == 58.0
    assert service.position_loop_interval_seconds() == pytest.approx(30.0)
    assert service.position_round_watchdog_seconds() == pytest.approx(180.0)
    assert service.position_round_work_budget_seconds() == pytest.approx(165.0)
    assert (
        service.position_round_work_budget_seconds()
        < service.position_round_watchdog_seconds()
    )


@pytest.mark.asyncio
async def test_position_review_group_deadline_shares_remaining_round_budget() -> None:
    loop = asyncio.get_running_loop()
    started = loop.time()
    round_deadline = started + 90.0

    group_deadline = TradingService._position_review_group_deadline(
        round_deadline,
        groups_remaining=3,
    )

    assert group_deadline is not None
    assert group_deadline - started == pytest.approx(30.0, abs=0.05)
    assert group_deadline < round_deadline


@pytest.mark.asyncio
async def test_strategy_mode_reuses_authoritative_empty_position_snapshot() -> None:
    service = TradingService.__new__(TradingService)
    service.strategy_learning_perf_timeout_seconds = lambda: 1.0  # type: ignore[method-assign]
    service.strategy_learning_account_timeout_seconds = lambda: 1.0  # type: ignore[method-assign]
    service.entry_position_exposure = SimpleNamespace(context=lambda positions: {})
    service.entry_symbol_universe = SimpleNamespace(
        open_position_group_count=lambda positions: len(positions)
    )
    service.okx_sync_service = SimpleNamespace(
        get_open_positions_context=lambda: pytest.fail(
            "an authoritative empty snapshot must not trigger another exchange read"
        )
    )
    service._recent_strategy_context_performance_snapshot = lambda _mode: (
        {},
        {"status": "fresh"},
    )
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)

    async def account_equity(_mode: str) -> float:
        return 100.0

    async def bounded_value(
        _label: str,
        awaitable: Any,
        _fallback: Any,
        _timeout: float,
        _timings: dict[str, Any],
    ) -> Any:
        return await awaitable

    service._strategy_context_account_equity = account_equity  # type: ignore[method-assign]
    service._bounded_strategy_context_value = bounded_value  # type: ignore[method-assign]
    service._entry_strategy_mode_context_policy = lambda: SimpleNamespace(
        build=lambda **_kwargs: {}
    )
    service.strategy_learning_service = None
    service._refresh_dynamic_capacity = lambda **kwargs: kwargs["strategy_context"]

    context = await service._strategy_mode_context(
        "paper",
        {"mode": "neutral"},
        open_positions=[],
    )

    assert context["account_equity"] == 100.0
    assert context["execution_mode"] == "paper"
    assert "paper_training_mode" not in context


def test_cached_promoted_champion_context_is_preserved() -> None:
    service = TradingService.__new__(TradingService)
    service._strategy_learning_context_cache = {
        "paper": {
            "created_at": datetime.now(UTC),
            "context": {
                "paper_strategy_champion": {
                    "active": True,
                    "paper_execution_permission": True,
                },
            },
        }
    }
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)

    context = service._recent_strategy_learning_context("paper")

    assert context is not None
    assert context["execution_mode"] == "paper"
    assert context["paper_strategy_champion"]["active"] is True


def test_cached_continuous_primary_context_is_preserved_without_promotion() -> None:
    service = TradingService.__new__(TradingService)
    service._strategy_learning_context_cache = {
        "paper": {
            "created_at": datetime.now(UTC),
            "context": {
                "paper_strategy_champion": {"active": False},
                "continuous_strategy_routing": {
                    "applied": True,
                    "current_route": {"primary": {"profile_id": "future-stable-primary"}},
                },
            },
        }
    }
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)

    context = service._recent_strategy_learning_context("paper")

    assert context is not None
    assert context["continuous_strategy_routing"]["current_route"]["primary"] == {
        "profile_id": "future-stable-primary"
    }


@pytest.mark.asyncio
async def test_position_review_slow_group_capacity_matches_watchdog_stage_budget() -> None:
    service = TradingService.__new__(TradingService)
    service.position_review_stage_timeout_seconds = lambda: 63.0  # type: ignore[method-assign]
    deadline = asyncio.get_running_loop().time() + 180.0

    capacity = service._position_review_slow_group_capacity(deadline)

    assert capacity == 2


@pytest.mark.asyncio
async def test_market_context_stage_uses_shared_deadline_and_fallback() -> None:
    service = TradingService.__new__(TradingService)
    cancelled = False
    timings: list[dict[str, Any]] = []

    async def slow_context() -> dict[str, Any]:
        nonlocal cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled = True
            raise
        return {"status": "late"}

    fallback = {"status": "analysis_budget_deferred"}
    result = await service._bounded_market_context_value(
        "memory_vector_context",
        slow_context(),
        fallback,
        deadline_monotonic=asyncio.get_running_loop().time() + 0.5,
        timeout_seconds=0.02,
        timings=timings,
    )

    assert result == fallback
    assert cancelled is True
    assert timings[0]["status"] == "timeout"
    assert timings[0]["allowed_timeout_seconds"] == 0.02


@pytest.mark.asyncio
async def test_market_context_stage_distinguishes_timeout_from_budget_defer() -> None:
    service = TradingService.__new__(TradingService)
    timings: list[dict[str, Any]] = []

    async def slow_context() -> dict[str, Any]:
        await asyncio.sleep(60)
        return {"status": "late"}

    deferred = {"status": "analysis_budget_deferred"}
    timed_out = {"status": "timeout", "reason": "local_ai_tools_context_timeout"}
    result = await service._bounded_market_context_value(
        "local_ai_tools_context",
        slow_context(),
        deferred,
        deadline_monotonic=asyncio.get_running_loop().time() + 0.5,
        timeout_seconds=0.02,
        timings=timings,
        timeout_fallback=timed_out,
    )

    assert result == timed_out
    assert timings[0]["status"] == "timeout"


@pytest.mark.asyncio
async def test_market_context_timeout_returns_before_stubborn_cleanup_finishes() -> None:
    service = TradingService.__new__(TradingService)
    cleanup_started = asyncio.Event()

    async def stubborn_context() -> dict[str, Any]:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cleanup_started.set()
            await asyncio.sleep(60)
            return {"status": "late"}
        return {"status": "late"}

    started = asyncio.get_running_loop().time()
    result = await service._bounded_market_context_value(
        "local_ai_tools_context",
        stubborn_context(),
        {"status": "fallback"},
        deadline_monotonic=asyncio.get_running_loop().time() + 0.5,
        timeout_seconds=0.01,
    )
    elapsed = asyncio.get_running_loop().time() - started

    assert result == {"status": "fallback"}
    assert cleanup_started.is_set()
    assert elapsed < 0.5


@pytest.mark.asyncio
async def test_market_context_outer_cancellation_detaches_child_task() -> None:
    service = TradingService.__new__(TradingService)
    child_cancelled = asyncio.Event()

    async def child_context() -> dict[str, Any]:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            child_cancelled.set()
            raise
        return {"status": "late"}

    task = asyncio.create_task(
        service._bounded_market_context_value(
            "memory_vector_context",
            child_context(),
            {"status": "fallback"},
            deadline_monotonic=asyncio.get_running_loop().time() + 5.0,
            timeout_seconds=5.0,
        )
    )
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)

    assert child_cancelled.is_set()


@pytest.mark.asyncio
async def test_strategy_context_timeout_returns_before_stubborn_cleanup_finishes() -> None:
    service = TradingService.__new__(TradingService)
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()

    async def stubborn_context() -> dict[str, Any]:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cleanup_started.set()
            await release_cleanup.wait()
        return {"status": "late"}

    started = asyncio.get_running_loop().time()
    result = await service._bounded_strategy_context_value(
        "account_equity",
        stubborn_context(),
        {"status": "fallback"},
        0.01,
    )
    elapsed = asyncio.get_running_loop().time() - started

    assert result == {"status": "fallback"}
    await asyncio.wait_for(cleanup_started.wait(), timeout=0.2)
    assert elapsed < 0.2
    release_cleanup.set()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_vector_memory_runs_in_parallel_with_expert_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._vector_memory_context_cache = {}
    service._vector_memory_context_tasks = {}
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    release = asyncio.Event()

    class FakeExpertMemoryService:
        async def context(self, _symbol: str) -> dict[str, Any]:
            await asyncio.sleep(0)
            return {
                "expert_memories": {},
                "expert_memories_flat": [],
                "memory_feedback": {},
            }

    class FakeVectorMemoryService:
        async def search(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            await release.wait()
            return {"enabled": True, "status": "ok", "hits": [{"id": 1}]}

    service.expert_memory_service = FakeExpertMemoryService()
    monkeypatch.setattr(trading_service.settings, "vector_memory_enabled", True)
    monkeypatch.setattr(
        trading_service,
        "get_vector_memory_service",
        lambda: FakeVectorMemoryService(),
    )

    first = await service._memory_context_with_vector_feedback("BTC/USDT")

    assert first["vector_memory_feedback"]["status"] == "background_refresh"
    assert first["vector_memory_feedback"]["is_hard_gate"] is False
    assert len(service._vector_memory_context_tasks) == 1

    release.set()
    await asyncio.gather(*service._vector_memory_context_tasks.values())
    second = await service._memory_context_with_vector_feedback("BTC/USDT")

    assert second["vector_memory_feedback"]["status"] == "ok"
    assert second["vector_memory_feedback"]["matched_count"] == 1
    assert second["vector_memory_feedback"]["hits"] == [{"id": 1}]


@pytest.mark.asyncio
async def test_expert_memory_context_refresh_does_not_block_market_analysis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TradingService.__new__(TradingService)
    service._expert_memory_context_cache = {}
    service._expert_memory_context_tasks = {}
    service._normalize_position_symbol = lambda symbol: str(symbol or "")
    service._safe_dict = TradingService._safe_dict.__get__(service, TradingService)
    release = asyncio.Event()
    calls = 0

    class FakeExpertMemoryService:
        async def context(self, _symbol: str) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            await release.wait()
            return {
                "expert_memories": {"trend_expert": [{"id": 7}]},
                "expert_memories_flat": [{"id": 7}],
                "memory_feedback": {"status": "available"},
            }

    service.expert_memory_service = FakeExpertMemoryService()
    monkeypatch.setattr(trading_service.settings, "vector_memory_enabled", False)

    first = await service._memory_context_with_vector_feedback("BTC/USDT")

    assert first["expert_memory_context_cache"]["status"] == "warming"
    assert first["expert_memories"] == {}
    assert len(service._expert_memory_context_tasks) == 1

    release.set()
    await asyncio.gather(*service._expert_memory_context_tasks.values())
    second = await service._memory_context_with_vector_feedback("BTC/USDT")

    assert calls == 1
    assert second["expert_memory_context_cache"]["status"] == "hit"
    assert second["expert_memories_flat"] == [{"id": 7}]


@pytest.mark.asyncio
async def test_market_local_ml_context_does_not_queue_behind_position_inference() -> None:
    service = TradingService.__new__(TradingService)
    lock = asyncio.Lock()
    await lock.acquire()
    service._local_ml_inference_lock = lock
    service.ml_signal_service = SimpleNamespace(
        predict=lambda _features: pytest.fail("queued market inference must not run"),
        strategy_blueprint=lambda: {
            "version": "blueprint-v1",
            "model_version": "champion-v1",
            "paper_execution_eligible": True,
            "live_execution_permission": False,
            "eligible_sides": ["long"],
        },
    )

    result = await service._local_ml_signal_context(
        SimpleNamespace(symbol="BTC/USDT"),
        lock_wait_seconds=0.01,
    )

    assert result["status"] == "analysis_budget_deferred"
    assert result["reason"] == "local_ml_inference_queue_busy"
    assert result["strategy_blueprint"]["eligible_sides"] == ["long"]
    assert lock.locked() is True
    lock.release()


@pytest.mark.asyncio
async def test_feature_batch_wait_cancels_slow_tasks() -> None:
    cancelled = False

    async def slow_task() -> tuple[str, Any]:
        nonlocal cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled = True
            raise
        return "SLOW/USDT", object()

    async def fast_task() -> tuple[str, Any]:
        return "FAST/USDT", object()

    tasks = [asyncio.create_task(fast_task()), asyncio.create_task(slow_task())]
    done, pending = await asyncio.wait(tasks, timeout=0.01)
    await trading_service.drain_cancelled_tasks(pending)

    assert len(done) == 1
    assert len(pending) == 1
    assert cancelled is True


@pytest.mark.asyncio
async def test_cancelled_feature_tasks_do_not_block_round_drain() -> None:
    cleanup_started = asyncio.Event()

    async def cancellation_resistant_task() -> None:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cleanup_started.set()
            await asyncio.sleep(60)

    task = asyncio.create_task(cancellation_resistant_task())
    await asyncio.sleep(0)

    started_at = asyncio.get_running_loop().time()
    await trading_service.drain_cancelled_tasks({task}, timeout_seconds=0.01)
    elapsed = asyncio.get_running_loop().time() - started_at

    assert cleanup_started.is_set()
    assert elapsed < 0.5
    assert task.cancelled() is False
    task.cancel()


@pytest.mark.asyncio
async def test_trading_service_stage_boundary_passes_duration() -> None:
    service = TradingService.__new__(TradingService)
    decision = _decision(Action.LONG)
    captured: dict[str, Any] = {}

    async def record_stage(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return {"ok": True}

    service._record_and_persist_decision_stage = record_stage  # type: ignore[method-assign]

    await service.record_and_persist_decision_stage(
        9,
        decision,
        "exchange_submit",
        "passed",
        "OKX 已返回",
        {"order_id": "1"},
        duration_sec=1.25,
    )

    assert captured["kwargs"]["duration_sec"] == 1.25
    assert captured["args"][:6] == (
        9,
        decision,
        "exchange_submit",
        "passed",
        "OKX 已返回",
        {"order_id": "1"},
    )


@pytest.mark.asyncio
async def test_ml_signal_service_completed_shadow_sample_boundary_calls_internal_owner():
    service = MLSignalService.__new__(MLSignalService)
    calls: list[str] = []

    async def completed_shadow_sample_count():
        calls.append("completed")
        return 321

    service._completed_shadow_sample_count = completed_shadow_sample_count  # type: ignore[method-assign]

    assert await service.completed_shadow_sample_count() == 321
    assert calls == ["completed"]


@pytest.mark.asyncio
async def test_ml_signal_auto_train_quarantines_before_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = MLSignalService()
    counts = [320, 318]
    calls: list[str] = []

    async def completed_shadow_sample_count() -> int:
        return counts.pop(0) if counts else 318

    async def quarantine_dirty_training_samples(**_kwargs: Any) -> dict[str, Any]:
        calls.append("quarantine")
        return {"scanned": 320, "quarantined": 2}

    def current_metadata() -> dict[str, Any]:
        return {"sample_count": 200, "last_trained_completed_shadow_sample_count": 200}

    async def load_rows(limit: int | None = None) -> list[Any]:
        assert limit is None
        calls.append("load_rows")
        return [object()]

    async def load_trade_samples() -> list[dict[str, Any]]:
        return []

    def quality_report(_rows: list[Any]) -> dict[str, Any]:
        calls.append("quality_report")
        return {"quality_report": {"totals": {"total": 1}}}

    def build_frame(_rows: list[Any]) -> pd.DataFrame:
        calls.append("build_frame")
        start = datetime(2026, 7, 24, tzinfo=UTC)
        return pd.DataFrame(
            [
                {
                    "id": index + 1,
                    "decision_group": f"shadow_decision:{index + 1}",
                    "label_timestamp": (start + timedelta(minutes=index * 61)).isoformat(),
                    "horizon_minutes": 30,
                }
                for index in range(40)
            ]
        )

    def train_frame(_frame: pd.DataFrame, **kwargs: Any) -> dict[str, Any]:
        calls.append(f"train_frame:{bool(kwargs['persist_artifact'])}")
        assert kwargs["completed_sample_count"] == 318
        now = datetime.now(UTC).isoformat()
        return {
            "version": now,
            "trained_at": now,
            "sample_count": 1200,
            "test_count": 240,
            "last_trained_completed_shadow_sample_count": 318,
            "training_run_mode": "persist" if kwargs["persist_artifact"] else "dry_run",
            "artifact_persisted": bool(kwargs["persist_artifact"]),
            "quality_report": {
                "data_quality_version": DATA_QUALITY_VERSION,
                "totals": {"total": 1200, "included": 1200, "downweighted": 0, "excluded": 0},
            },
            "metrics": {
                "long_auc": 0.64,
                "short_auc": 0.63,
                "long_pr_auc": 0.60,
                "short_pr_auc": 0.59,
                "long_accuracy": 0.61,
                "short_accuracy": 0.60,
                "top_long_avg_return_pct": 0.16,
                "bottom_long_avg_return_pct": -0.03,
                "top_short_avg_return_pct": 0.15,
                "bottom_short_avg_return_pct": -0.02,
                "top_long_win_rate": 0.72,
                "bottom_long_win_rate": 0.41,
                "top_short_win_rate": 0.71,
                "bottom_short_win_rate": 0.40,
            },
        }

    service._completed_shadow_sample_count = completed_shadow_sample_count  # type: ignore[method-assign]
    service._current_metadata = current_metadata  # type: ignore[method-assign]
    service._quarantine_dirty_training_samples = quarantine_dirty_training_samples  # type: ignore[method-assign]
    service._ensure_loaded = lambda: None  # type: ignore[method-assign]
    service.artifact_registry = SimpleNamespace(
        promote_candidate=lambda _evidence: SimpleNamespace(version="candidate-v1")
    )
    monkeypatch.setattr(trading_service, "datetime", datetime)
    monkeypatch.setattr("services.ml_training_dataset.load_shadow_training_rows", load_rows)
    monkeypatch.setattr("services.ml_signal_service.shadow_training_quality_report", quality_report)
    monkeypatch.setattr("services.ml_signal_service.build_training_frame", build_frame)
    monkeypatch.setattr("services.ml_signal_service.train_from_frame", train_frame)
    monkeypatch.setattr(
        "services.ml_training_dataset.load_authoritative_trade_training_samples",
        load_trade_samples,
    )

    result = await service.maybe_auto_train(force=True)

    assert result["trained"] is True
    assert result["completed_sample_count"] == 318
    assert result["training_quarantine"]["quarantined"] == 2
    assert calls[:6] == [
        "load_rows",
        "build_frame",
        "quarantine",
        "load_rows",
        "quality_report",
        "build_frame",
    ]
    assert calls[-2:] == ["train_frame:False", "train_frame:True"]


@pytest.mark.asyncio
async def test_entry_policy_uses_injected_high_risk_review_gate_boundary():
    calls: list[tuple[str, str, int]] = []

    class FakeGate:
        async def evaluate(self, decision, model_mode, open_positions):
            calls.append((decision.symbol, model_mode, len(open_positions)))
            return "review-blocked"

    policy = EntryPolicy(high_risk_review_gate=FakeGate())

    reason = await policy.high_risk_review_gate(
        _decision(Action.LONG),
        "paper",
        [{"is_open": True}],
    )

    assert reason == "review-blocked"
    assert calls == [("BTC/USDT", "paper", 1)]


def test_exit_policy_uses_injected_exit_position_matcher_boundary():
    calls: list[tuple[str, str]] = []

    class FakeMatcher:
        def has_matching_position(self, positions, model_name, decision):
            calls.append((model_name, decision.symbol))
            return True

    policy = ExitPolicy(exit_position_matcher=FakeMatcher())

    assert policy.has_matching_position([], "ensemble_trader", _decision(Action.CLOSE_LONG))
    assert calls == [("ensemble_trader", "BTC/USDT")]


def test_exit_policy_fails_fast_without_exit_position_matcher_dependency():
    policy = ExitPolicy()

    with pytest.raises(RuntimeError, match="exit_position_matcher"):
        policy.has_matching_position([], "ensemble_trader", _decision(Action.CLOSE_LONG))


def test_exit_policy_allows_non_exit_without_exit_position_matcher_dependency():
    policy = ExitPolicy()

    assert policy.has_matching_position([], "ensemble_trader", _decision(Action.LONG))


@pytest.mark.asyncio
async def test_exit_policy_uses_injected_exit_position_snapshot_boundary():
    calls: list[tuple[str, str]] = []

    class FakeSnapshot:
        async def refresh_positions(self, open_positions):
            calls.append(("refresh", str(len(open_positions or []))))
            if open_positions is not None:
                open_positions[:] = []
            return []

        async def has_matching_exchange_position(self, model_name, decision):
            calls.append((model_name, decision.symbol))
            return False

    class FakeMatcher:
        def has_matching_position(self, positions, model_name, decision):
            return False

    policy = ExitPolicy(
        exit_position_matcher=FakeMatcher(),
        exit_position_snapshot=FakeSnapshot(),
    )
    open_positions = [{"symbol": "BTC/USDT"}]

    result = await policy.evaluate(
        _decision(Action.CLOSE_LONG),
        "ensemble_trader",
        open_positions,
    )

    assert open_positions == []
    assert result.passed is False
    assert result.blocker == "no_matching_exit_position"
    assert calls == [("refresh", "1"), ("ensemble_trader", "BTC/USDT")]


@pytest.mark.asyncio
async def test_execution_service_fails_fast_without_execution_lock_dependency():
    service = ExecutionService()

    with pytest.raises(RuntimeError, match="execution_lock"):
        await service.execute_candidate(
            "BTC/USDT",
            "ensemble_trader",
            _decision(Action.LONG),
            SimpleNamespace(warnings=[]),
            123,
            {"warnings": [], "decisions": [], "executions": []},
            open_positions=[],
        )


@pytest.mark.asyncio
async def test_execution_service_fails_fast_without_runtime_boundaries():
    lock = asyncio.Lock()
    service = ExecutionService(execution_lock=lock)

    with pytest.raises(RuntimeError, match="risk_event_logger"):
        await service.execute_candidate(
            "BTC/USDT",
            "ensemble_trader",
            _decision(Action.LONG),
            SimpleNamespace(warnings=[]),
            123,
            {"warnings": [], "decisions": [], "executions": []},
            open_positions=[],
        )


@pytest.mark.asyncio
async def test_entry_policy_blocks_stale_signal_before_okx_submit():
    stale_reason = "AI 信号已过有效期，等待下一轮新行情。"

    class FakeFreshness:
        def stale_decision_reason(self, decision):
            return stale_reason

    decision = _decision(Action.LONG)
    decision.raw_response = {"opportunity_score": {"score": 0.0}}
    result = await EntryPolicy(decision_freshness=FakeFreshness()).evaluate(
        decision,
        "ensemble_trader",
        "paper",
        [],
    )

    assert result.passed is False
    assert result.blocker == "stale_decision"
    assert result.reason == stale_reason


@pytest.mark.asyncio
async def test_exit_policy_blocks_when_local_and_okx_position_are_missing():
    missing_reason = "没有找到 BTC/USDT 对应的可平多单仓位，未向 OKX 提交平仓单。"

    class FakeSnapshot:
        def __init__(self):
            self.reconciled = False

        async def refresh_positions(self, open_positions):
            self.reconciled = True
            if open_positions is not None:
                open_positions[:] = []
            return []

        async def has_matching_exchange_position(self, model_name, decision):
            return False

    class FakeMatcher:
        def has_matching_position(self, positions, model_name, decision):
            return False

    snapshot = FakeSnapshot()
    open_positions = [{"symbol": "BTC/USDT"}]
    result = await ExitPolicy(
        exit_position_matcher=FakeMatcher(),
        exit_position_snapshot=snapshot,
    ).evaluate(
        _decision(Action.CLOSE_LONG),
        "ensemble_trader",
        open_positions,
    )

    assert snapshot.reconciled is True
    assert open_positions == []
    assert result.passed is False
    assert result.blocker == "no_matching_exit_position"
    assert result.reason == missing_reason


@pytest.mark.asyncio
async def test_exit_policy_blocks_unknown_okx_position_snapshot_separately():
    class FakeSnapshot:
        def __init__(self):
            self.reconciled = False

        async def refresh_positions(self, open_positions):
            self.reconciled = True
            return []

        async def has_matching_exchange_position(self, model_name, decision):
            return None

    class FakeMatcher:
        def has_matching_position(self, positions, model_name, decision):
            return False

    snapshot = FakeSnapshot()
    result = await ExitPolicy(
        exit_position_matcher=FakeMatcher(),
        exit_position_snapshot=snapshot,
    ).evaluate(
        _decision(Action.CLOSE_LONG),
        "ensemble_trader",
        [],
    )

    assert snapshot.reconciled is True
    assert result.passed is False
    assert result.blocker == "exchange_position_snapshot_unavailable"
    assert result.reason is not None
    assert "OKX" in result.reason


@pytest.mark.asyncio
async def test_sync_service_reconcile_positions_owns_lock_boundary():
    lock = asyncio.Lock()
    calls: list[str] = []

    service = OkxSyncService(exchange_reconcile_lock=lock)

    async def fake_reconcile():
        assert lock.locked()
        calls.append("reconciled")
        return [{"symbol": "BTC/USDT", "side": "long"}]

    service.reconcile_exchange_positions = fake_reconcile  # type: ignore[method-assign]
    result = await service.reconcile_positions("unit test")

    assert result == [{"symbol": "BTC/USDT", "side": "long"}]
    assert calls == ["reconciled"]


def test_sync_service_does_not_keep_legacy_orchestrator_reference():
    service = OkxSyncService()

    assert not hasattr(service, "orchestrator")


@pytest.mark.asyncio
async def test_sync_service_records_reconcile_timeout_through_injected_boundary():
    lock = asyncio.Lock()
    recorded_errors: list[str] = []
    completed = asyncio.Event()
    cancelled = False

    service = OkxSyncService(
        exchange_reconcile_lock=lock,
        round_error_recorder=recorded_errors.append,
    )

    async def slow_reconcile():
        nonlocal cancelled
        try:
            await asyncio.sleep(0.03)
        except asyncio.CancelledError:
            cancelled = True
            raise
        completed.set()
        return [{"symbol": "BTC/USDT"}]

    service.reconcile_exchange_positions = slow_reconcile  # type: ignore[method-assign]
    result = await service.reconcile_positions("unit test", timeout_seconds=0.01)

    assert result == []
    assert len(recorded_errors) == 1
    assert "unit test" in recorded_errors[0]
    assert "timed out" in recorded_errors[0]
    assert lock.locked() is True
    await asyncio.wait_for(completed.wait(), timeout=0.2)
    await asyncio.sleep(0)
    assert cancelled is False
    assert lock.locked() is False


@pytest.mark.asyncio
async def test_sync_service_close_fill_timeout_is_degraded_not_round_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_errors: list[str] = []
    monkeypatch.setattr(sync_module, "EXCHANGE_CLOSE_FILL_LOOKUP_TIMEOUT_SECONDS", 0.001)
    service = OkxSyncService(round_error_recorder=recorded_errors.append)

    async def slow_close_fill(_position):
        await asyncio.sleep(0.05)
        return {"order_id": "should-not-finish"}

    result = await service._find_exchange_close_fill_with_timeout(
        slow_close_fill,
        SimpleNamespace(id=21, symbol="BTC/USDT", side="long"),
        context="unit test",
    )

    assert result == {"lookup_unavailable": True, "error": "timeout"}
    assert recorded_errors == []
    degraded_rows = service._with_reconcile_degraded_rows([])
    assert degraded_rows == [
        {
            "kind": "close_fill_lookup_unavailable",
            "source": "okx_authoritative_current_position",
            "requires_attention": False,
            "degraded": True,
            "note": (
                "exchange close-fill lookup timed out during unit test; "
                "skipping local close reconciliation for this position this round"
            ),
            "symbol": "BTC/USDT",
            "side": "long",
            "error": "timeout",
        }
    ]


@pytest.mark.asyncio
async def test_sync_service_close_fill_lookup_defers_when_reconcile_budget_is_low() -> None:
    recorded_errors: list[str] = []
    service = OkxSyncService(round_error_recorder=recorded_errors.append)
    service._reconcile_deadline_monotonic = asyncio.get_running_loop().time() + 0.1
    called = False

    async def should_not_call(_position):
        nonlocal called
        called = True
        return {"order_id": "unexpected"}

    result = await service._find_exchange_close_fill_with_timeout(
        should_not_call,
        SimpleNamespace(id=22, symbol="ETH/USDT", side="short"),
        context="missing exchange position",
    )

    assert result == {"lookup_unavailable": True, "error": "deadline_budget_exhausted"}
    assert called is False
    assert recorded_errors == []
    degraded_rows = service._with_reconcile_degraded_rows([])
    assert degraded_rows[0]["kind"] == "close_fill_lookup_deferred"
    assert degraded_rows[0]["requires_attention"] is False
    assert degraded_rows[0]["degraded"] is True
    assert degraded_rows[0]["symbol"] == "ETH/USDT"
    assert degraded_rows[0]["side"] == "short"


def test_okx_authoritative_degraded_optional_rows_do_not_block_entries() -> None:
    service = TradingService.__new__(TradingService)
    service._okx_authoritative_sync_status_payload = lambda _now=None: {  # type: ignore[method-assign]
        "status": "ok",
        "last_error": None,
        "last_requires_attention_count": 0,
        "last_samples": [
            {
                "kind": "close_fill_lookup_unavailable",
                "requires_attention": False,
                "degraded": True,
                "symbol": "BTC/USDT",
            }
        ],
    }

    assert service._okx_authoritative_sync_entry_block_reason() is None


@pytest.mark.asyncio
async def test_sync_service_skips_duplicate_reconcile_without_recording_error():
    lock = asyncio.Lock()
    recorded_errors: list[str] = []
    calls = 0

    service = OkxSyncService(
        exchange_reconcile_lock=lock,
        round_error_recorder=recorded_errors.append,
    )

    async def slow_reconcile():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return [{"symbol": "BTC/USDT"}]

    service.reconcile_exchange_positions = slow_reconcile  # type: ignore[method-assign]

    running = asyncio.create_task(service.reconcile_positions("market", timeout_seconds=1.0))
    await asyncio.sleep(0)
    duplicate = await service.reconcile_positions(
        "position",
        timeout_seconds=1.0,
        lock_wait_seconds=0.001,
    )
    result = await running

    assert result == [{"symbol": "BTC/USDT"}]
    assert duplicate == []
    assert calls == 1
    assert recorded_errors == []


@pytest.mark.asyncio
async def test_sync_service_fails_fast_without_reconcile_lock_dependency():
    service = OkxSyncService()

    with pytest.raises(RuntimeError, match="exchange_reconcile_lock"):
        await service.reconcile_positions("unit test")


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_fails_fast_without_boundaries():
    service = OkxSyncService()

    with pytest.raises(RuntimeError, match="symbol_normalizer"):
        await service.reconcile_exchange_positions()


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_uses_injected_paper_okx_boundary():
    service = OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: None,
    )

    assert await service.reconcile_exchange_positions() == []


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_defers_when_order_fact_writer_is_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ScalarResult:
        def scalar(self) -> bool:
            return False

    class _LockConnection:
        async def execute(self, _statement: Any, _params: dict[str, Any]) -> _ScalarResult:
            return _ScalarResult()

        async def commit(self) -> None:
            raise AssertionError("busy lock must not commit")

        async def invalidate(self) -> None:
            raise AssertionError("busy lock must not invalidate")

    class _LockContext:
        async def __aenter__(self) -> _LockConnection:
            return _LockConnection()

        async def __aexit__(self, _exc_type, _exc, _tb) -> None:
            return None

    class _Engine:
        def connect(self) -> _LockContext:
            return _LockContext()

    async def fake_get_engine():
        return _Engine()

    monkeypatch.setattr(sync_module.settings, "database_url", "postgresql+asyncpg://test")
    monkeypatch.setattr(sync_module, "get_engine", fake_get_engine)
    service = OkxSyncService()
    service._reconcile_exchange_positions_unlocked = lambda: pytest.fail(
        "reconciliation must defer while the order fact writer owns the lock"
    )

    assert await service.reconcile_exchange_positions() == []


@pytest.mark.asyncio
async def test_sync_service_reuses_recent_authoritative_snapshot_after_position_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePaperOKX:
        async def get_positions_strict(self):
            raise TimeoutError

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return []

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    async def protection_map(_paper_okx, exchange_positions):
        assert exchange_positions == []
        return {}

    async def fallback_protection(_session, **_kwargs):
        return {}

    paper_okx = FakePaperOKX()
    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)
    service = OkxSyncService(
        symbol_normalizer=lambda symbol: str(symbol or ""),
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: paper_okx,
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
        datetime_from_ms_parser=lambda _timestamp_ms: datetime.now(UTC),
        **_noop_reconcile_close_boundaries(),
    )
    service._remember_authoritative_position_snapshot("paper", paper_okx, [])

    result = await service.reconcile_exchange_positions()

    assert len(result) == 1
    assert result[0]["kind"] == "position_snapshot_reused"
    assert result[0]["degraded"] is True
    assert result[0]["requires_attention"] is False
    assert result[0]["error"] == "timeout"


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_requires_protection_boundary():
    class FakePaperOKX:
        async def get_positions_strict(self):
            return []

    service = OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
    )

    with pytest.raises(RuntimeError, match="exchange_protection_map_provider"):
        await service.reconcile_exchange_positions()


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_requires_snapshot_syncer():
    class FakePaperOKX:
        async def get_positions_strict(self):
            return []

    async def protection_map(_paper_okx, _exchange_positions):
        return {}

    async def fallback_protection(_session, **_kwargs):
        return {}

    service = OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
    )

    with pytest.raises(RuntimeError, match="local_position_snapshot_syncer"):
        await service.reconcile_exchange_positions()


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_requires_datetime_parser():
    class FakePaperOKX:
        async def get_positions_strict(self):
            return []

    async def protection_map(_paper_okx, _exchange_positions):
        return {}

    async def fallback_protection(_session, **_kwargs):
        return {}

    service = OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
    )

    with pytest.raises(RuntimeError, match="datetime_from_ms_parser"):
        await service.reconcile_exchange_positions()


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_requires_close_fill_finder():
    class FakePaperOKX:
        async def get_positions_strict(self):
            return []

    async def protection_map(_paper_okx, _exchange_positions):
        return {}

    async def fallback_protection(_session, **_kwargs):
        return {}

    service = OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
        datetime_from_ms_parser=lambda _timestamp_ms: datetime.now(UTC),
    )

    with pytest.raises(RuntimeError, match="exchange_close_fill_finder"):
        await service.reconcile_exchange_positions()


@pytest.mark.asyncio
async def test_sync_service_close_fill_lookup_timeout_is_phase_specific(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    errors: list[str] = []
    service = OkxSyncService(round_error_recorder=errors.append)
    monkeypatch.setattr(sync_module, "EXCHANGE_CLOSE_FILL_LOOKUP_TIMEOUT_SECONDS", 0.001)

    async def slow_lookup(_position):
        await asyncio.sleep(0.05)
        return {"order_id": "late-close"}

    result = await service._find_exchange_close_fill_with_timeout(
        slow_lookup,
        SimpleNamespace(id=7, symbol="LINK/USDT", side="short"),
        context="missing exchange position",
    )

    assert result == {"lookup_unavailable": True, "error": "timeout"}
    assert errors == []
    degraded_rows = service._with_reconcile_degraded_rows([])
    assert degraded_rows[0]["kind"] == "close_fill_lookup_unavailable"
    assert degraded_rows[0]["requires_attention"] is False
    assert degraded_rows[0]["degraded"] is True
    assert degraded_rows[0]["symbol"] == "LINK/USDT"
    assert degraded_rows[0]["side"] == "short"


@pytest.mark.asyncio
async def test_sync_service_protection_timeout_is_unavailable_not_empty_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = OkxSyncService()
    monkeypatch.setattr(sync_module, "EXCHANGE_PROTECTION_MAP_TIMEOUT_SECONDS", 0.001)

    async def slow_provider(_executor, _positions):
        await asyncio.sleep(0.05)
        return {}

    result = await service._fetch_exchange_protection_map_with_timeout(
        slow_provider,
        object(),
        [{"symbol": "BTC/USDT", "contracts": "1"}],
    )

    assert result is None
    degraded_rows = service._with_reconcile_degraded_rows([])
    assert degraded_rows[0]["kind"] == "protection_order_map_unavailable"


@pytest.mark.asyncio
async def test_sync_service_missing_market_symbol_close_fill_returns_empty_without_round_error() -> (
    None
):
    errors: list[str] = []
    service = OkxSyncService(round_error_recorder=errors.append)

    async def missing_market_lookup(_position):
        raise RuntimeError("okx does not have market symbol NG/USDT:USDT")

    result = await service._find_exchange_close_fill_with_timeout(
        missing_market_lookup,
        SimpleNamespace(id=1599, symbol="NG/USDT", side="short"),
        context="missing exchange position",
    )

    assert result == {}
    assert errors == []


@pytest.mark.asyncio
async def test_sync_service_missing_market_symbol_active_order_returns_no_active_order():
    class FakeExecutor:
        async def get_open_orders_strict(self, _symbol):
            raise RuntimeError("okx does not have market symbol NG/USDT:USDT")

    async def okx_executor(_mode):
        return FakeExecutor()

    service = OkxSyncService(
        symbol_normalizer=lambda symbol: str(symbol or ""),
        okx_executor_provider=okx_executor,
    )

    active = await service.active_exchange_order_for_local_position(
        SimpleNamespace(
            id=1599,
            execution_mode="paper",
            symbol="NG/USDT",
            side="short",
        )
    )

    assert active is None


@pytest.mark.asyncio
async def test_sync_service_quarantines_orphan_local_position_without_close_fill(
    monkeypatch: pytest.MonkeyPatch,
):
    created_at = datetime.now(UTC) - timedelta(days=2)
    local_position = SimpleNamespace(
        id=1599,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="NG/USDT",
        side="short",
        is_open=True,
        entry_price=3.339,
        current_price=3.333,
        quantity=1.0,
        leverage=2.0,
        unrealized_pnl=0.006,
        realized_pnl=0.0,
        stop_loss_price=3.39,
        take_profit_price=3.094,
        created_at=created_at,
        closed_at=None,
    )
    created_orders: list[dict[str, Any]] = []
    decision_logs: list[dict[str, Any]] = []
    quarantine_reflections: list[Any] = []

    class FakeSession:
        async def refresh(self, _pos):
            return None

        def add(self, row):
            quarantine_reflections.append(row)

    class FakePaperOKX:
        async def get_positions_strict(self):
            return []

    class FakeExecutor:
        async def get_open_orders_strict(self, _symbol):
            raise RuntimeError("okx does not have market symbol NG/USDT:USDT")

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [local_position]

        async def create_order(self, payload):
            created_orders.append(payload)

    class FakeAccountRepository:
        def __init__(self, _session):
            pass

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    async def protection_map(_paper_okx, _exchange_positions):
        return {}

    async def fallback_protection(_session, **_kwargs):
        return {}

    async def close_fill(_pos):
        raise RuntimeError("okx does not have market symbol NG/USDT:USDT")

    async def okx_executor(_mode):
        return FakeExecutor()

    async def entry_fee(_session, _pos, close_qty):
        assert close_qty == 1.0
        return 0.0016695

    async def log_close_decision(**kwargs):
        decision_logs.append(kwargs)
        return 8801

    async def fresh_feature_vector(_symbol):
        return SimpleNamespace(current_price=3.333)

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=lambda symbol: str(symbol or ""),
        okx_executor_provider=okx_executor,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
        datetime_from_ms_parser=lambda _timestamp_ms: datetime.now(UTC),
        exchange_close_fill_finder=close_fill,
        fresh_feature_vector_provider=fresh_feature_vector,
        market_value_reader=lambda source, key: getattr(source, key, None),
        entry_fee_provider=entry_fee,
        exchange_sync_close_decision_logger=log_close_decision,
        trade_reflection_recorder=lambda *_args, **_kwargs: None,
        position_margin_calculator=lambda notional, leverage: notional / float(leverage or 1.0),
        memory_position_remover=lambda _model_name, _symbol, _side: None,
    ).reconcile_exchange_positions()

    assert local_position.is_open is False
    assert local_position.realized_pnl == 0.0
    assert local_position.unrealized_pnl == 0.0
    assert local_position.closed_at is not None
    assert local_position.close_exchange_order_id == "okx_orphan_quarantine:1599"
    assert created_orders == []
    assert decision_logs == []
    assert len(quarantine_reflections) == 1
    assert quarantine_reflections[0].source == sync_module.ORPHAN_QUARANTINE_REFLECTION_SOURCE
    assert (
        quarantine_reflections[0].expert_lessons["training_policy"] == "exclude_until_manual_trust"
    )
    assert result[0]["kind"] == "orphan_local_position_quarantined"
    assert result[0]["source"] == "okx_authoritative_current_position"
    assert result[0]["requires_attention"] is False
    assert result[0]["training_policy"] == "exclude_until_manual_trust"
    assert "quarantined" in result[0]["note"]


@pytest.mark.asyncio
async def test_sync_service_quarantines_position_created_from_entry_close_fill(
    monkeypatch: pytest.MonkeyPatch,
):
    created_at = datetime.now(UTC)
    local_position = SimpleNamespace(
        id=4174,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="LINK/USDT",
        side="long",
        is_open=True,
        entry_price=7.9,
        current_price=7.895,
        quantity=3.8,
        leverage=1.0,
        unrealized_pnl=-0.019,
        realized_pnl=0.0,
        stop_loss_price=None,
        take_profit_price=None,
        entry_exchange_order_id="3730002078048428032",
        close_exchange_order_id=None,
        created_at=created_at,
        closed_at=None,
    )
    entry_order = SimpleNamespace(
        execution_mode="paper",
        exchange_order_id="3730002078048428032",
        okx_sync_status="okx_confirmed",
        okx_fill_contracts=3.8,
        okx_fill_pnl=-0.5472,
        okx_raw_fills={
            "fills_history_confirmed": True,
            "order_id": "3730002078048428032",
            "inst_id": "LINK-USDT-SWAP",
            "contracts": 3.8,
            "fill_pnl": -0.5472,
        },
    )
    quarantine_reflections: list[Any] = []
    close_fill_calls: list[Any] = []

    class FakeScalarResult:
        def all(self):
            return [entry_order]

    class FakeExecuteResult:
        def scalars(self):
            return FakeScalarResult()

    class FakeSession:
        async def refresh(self, _pos):
            return None

        async def execute(self, _statement):
            return FakeExecuteResult()

        def add(self, row):
            quarantine_reflections.append(row)

    class FakePaperOKX:
        async def get_positions_strict(self):
            return []

    class FakeExecutor:
        async def get_open_orders_strict(self, _symbol):
            return []

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [local_position]

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    async def close_fill(pos):
        close_fill_calls.append(pos)
        return {}

    async def okx_executor(_mode):
        return FakeExecutor()

    async def protection_map(_paper_okx, _exchange_positions):
        return {}

    async def fallback_protection(_session, **_kwargs):
        return {}

    async def fresh_feature_vector(_symbol):
        return SimpleNamespace(current_price=7.895)

    async def entry_fee(_session, _pos, _close_qty):
        return 0.0

    async def log_close_decision(**_kwargs):
        return None

    async def record_reflection(*_args, **_kwargs):
        return None

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=lambda symbol: str(symbol or ""),
        okx_executor_provider=okx_executor,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
        datetime_from_ms_parser=lambda _timestamp_ms: datetime.now(UTC),
        exchange_close_fill_finder=close_fill,
        fresh_feature_vector_provider=fresh_feature_vector,
        market_value_reader=lambda source, key: getattr(source, key, None),
        entry_fee_provider=entry_fee,
        exchange_sync_close_decision_logger=log_close_decision,
        trade_reflection_recorder=record_reflection,
        position_margin_calculator=lambda notional, leverage: notional / float(leverage or 1.0),
        memory_position_remover=lambda _model_name, _symbol, _side: None,
    ).reconcile_exchange_positions()

    assert close_fill_calls == []
    assert local_position.is_open is False
    assert local_position.close_exchange_order_id == "okx_orphan_quarantine:4174"
    assert (
        quarantine_reflections[0]
        .expert_lessons["repair_plan"]["reason"]
        .startswith("The local entry order is an OKX-confirmed close/reduce fill")
    )
    assert result[0]["kind"] == "entry_order_close_fill_position_quarantined"
    assert result[0]["requires_attention"] is False
    assert result[0]["training_policy"] == "exclude_until_manual_trust"


@pytest.mark.asyncio
async def test_current_position_management_refresh_allows_missing_protection() -> None:
    async def account_equity(_mode: str) -> dict[str, float]:
        return {"equity": 1000.0}

    service = OkxSyncService(account_equity_provider=account_equity)

    refreshed = await service._refresh_current_position_management_contracts(
        session=SimpleNamespace(),
        positions=[],
        exchange_positions=[
            {
                "symbol": "BTC/USDT:USDT",
                "side": "long",
                "contracts": 1.0,
                "contractSize": 1.0,
                "entryPrice": 100.0,
                "markPrice": 101.0,
                "info": {"instId": "BTC-USDT-SWAP", "pos": "1", "ctVal": "1"},
            }
        ],
        protection_by_key={},
        symbol_normalizer=normalize_trading_symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
    )

    assert refreshed == 0


@pytest.mark.asyncio
async def test_current_position_management_refresh_bulk_loads_entry_orders_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def account_equity(_mode: str) -> dict[str, float]:
        return {"equity": 1000.0}

    positions = [
        SimpleNamespace(
            id=1,
            is_open=True,
            execution_mode="paper",
            symbol="BTC/USDT",
            side="long",
            quantity=2.0,
            entry_fee=0.0,
            entry_exchange_order_id="btc-entry",
            current_management_contract={},
            updated_at=None,
        ),
        SimpleNamespace(
            id=2,
            is_open=True,
            execution_mode="paper",
            symbol="ETH/USDT",
            side="short",
            quantity=3.0,
            entry_fee=0.0,
            entry_exchange_order_id="eth-entry",
            current_management_contract={},
            updated_at=None,
        ),
    ]
    orders = [
        SimpleNamespace(
            exchange_order_id="btc-entry",
            decision_id=11,
            status=OrderStatus.FILLED.value,
            price=100.0,
            quantity=2.0,
            okx_raw_fills={
                "fills_history_confirmed": True,
                "order_id": "btc-entry",
                "fee_abs": 0.2,
            },
        ),
        SimpleNamespace(
            exchange_order_id="eth-entry",
            decision_id=12,
            status=OrderStatus.FILLED.value,
            price=50.0,
            quantity=3.0,
            okx_raw_fills={
                "fills_history_confirmed": True,
                "order_id": "eth-entry",
                "fee_abs": 0.3,
            },
        ),
    ]
    decisions = [
        SimpleNamespace(
            id=11,
            symbol="BTC/USDT",
            action="open_long",
            is_paper=True,
            was_executed=True,
            decision_learning_snapshot={"profit_risk_sizing": {"risk_fraction": 0.01}},
        ),
        SimpleNamespace(
            id=12,
            symbol="ETH/USDT",
            action="open_short",
            is_paper=True,
            was_executed=True,
            decision_learning_snapshot={"profit_risk_sizing": {"risk_fraction": 0.01}},
        ),
    ]

    class FakeScalarResult:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return self

        def all(self):
            return self.rows

    class FakeSession:
        execute_count = 0

        async def execute(self, _statement):
            self.execute_count += 1
            if "FOR UPDATE" in str(_statement):
                position_ids = _statement.compile().params["id_1"]
                return FakeScalarResult([
                    position for position in positions if position.id in position_ids
                ])
            return FakeScalarResult(orders if self.execute_count == 1 else decisions)

    monkeypatch.setattr(
        sync_module,
        "validate_entry_contract_lineage",
        lambda _decision, _orders: ({"contract_complete": True}, []),
    )

    session = FakeSession()
    protection_by_key = {
        ("BTC/USDT", "long"): {
            "stop_loss_price": 98.0,
            "take_profit_price": 110.0,
            "protection_orders": [
                {
                    "algo_id": "btc-oco",
                    "state": "live",
                    "contracts": 2.0,
                    "reduce_only": True,
                    "stop_loss_price": 98.0,
                    "take_profit_price": 110.0,
                }
            ],
        },
        ("ETH/USDT", "short"): {
            "stop_loss_price": 52.0,
            "take_profit_price": 45.0,
            "protection_orders": [
                {
                    "algo_id": "eth-oco",
                    "state": "live",
                    "contracts": 3.0,
                    "reduce_only": True,
                    "stop_loss_price": 52.0,
                    "take_profit_price": 45.0,
                }
            ],
        },
    }

    refreshed = await OkxSyncService(
        account_equity_provider=account_equity
    )._refresh_current_position_management_contracts(
        session=session,
        positions=positions,
        exchange_positions=[
            {
                "symbol": "BTC/USDT:USDT",
                "side": "long",
                "contracts": 2.0,
                "contractSize": 1.0,
                "entryPrice": 100.0,
                "markPrice": 101.0,
                "info": {"instId": "BTC-USDT-SWAP", "pos": "2", "ctVal": "1"},
            },
            {
                "symbol": "ETH/USDT:USDT",
                "side": "short",
                "contracts": 3.0,
                "contractSize": 1.0,
                "entryPrice": 50.0,
                "markPrice": 49.0,
                "info": {"instId": "ETH-USDT-SWAP", "pos": "-3", "ctVal": "1"},
            },
        ],
        protection_by_key=protection_by_key,
        symbol_normalizer=normalize_trading_symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
    )

    assert refreshed == 2
    assert session.execute_count == 4
    assert positions[0].current_management_contract["original_entry_contract_status"] == "complete_at_entry"
    assert positions[1].current_management_contract["original_entry_contract_status"] == "complete_at_entry"
    assert positions[0].current_management_contract["entry_fee_usdt"] == 0.2
    assert positions[1].current_management_contract["entry_fee_usdt"] == 0.3


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_uses_injected_snapshot_syncer(
    monkeypatch: pytest.MonkeyPatch,
):
    local_position = SimpleNamespace(
        id=11,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="BTC/USDT",
        side="long",
        is_open=True,
        stop_loss_price=90.0,
        take_profit_price=130.0,
    )
    sync_calls: list[dict[str, Any]] = []
    fallback_calls: list[dict[str, Any]] = []

    class FakePaperOKX:
        async def get_positions_strict(self):
            return [
                {
                    "symbol": "BTC/USDT",
                    "side": "long",
                    "contracts": "2",
                    "contractSize": "0.5",
                    "entryPrice": "100",
                    "markPrice": "111",
                    "leverage": "3",
                    "unrealizedPnl": "11",
                }
            ]

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [local_position]

    class FakeAccountRepository:
        def __init__(self, _session):
            pass

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    async def protection_map(_paper_okx, _exchange_positions):
        return {
            ("BTC/USDT", "long"): {
                "stop_loss_price": 95.0,
                "take_profit_price": 125.0,
            }
        }

    async def fallback_protection(_session, **kwargs):
        fallback_calls.append(kwargs)
        return {
            "stop_loss_price": 91.0,
            "take_profit_price": 131.0,
            "reanchored_from_stale_submission": True,
        }

    def sync_snapshot(positions, **kwargs):
        sync_calls.append({"positions": positions, "kwargs": kwargs})
        return True

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=sync_snapshot,
        datetime_from_ms_parser=lambda _timestamp_ms: datetime.now(UTC),
        **_noop_reconcile_close_boundaries(),
    ).reconcile_exchange_positions()

    assert result == [
        {
            "kind": "snapshot_update",
            "source": "okx_authoritative_current_position",
            "model_name": "ensemble_trader",
            "symbol": "BTC/USDT",
            "side": "long",
            "quantity": 1.0,
            "current_price": 111.0,
            "note": "OKX 持仓数量或价格已变化，本地持仓快照已同步更新。",
        }
    ]
    assert sync_calls == [
        {
            "positions": [local_position],
            "kwargs": {
                "exchange_quantity": 1.0,
                "current_price": 111.0,
                "entry_price": 100.0,
                "leverage": 3.0,
                "exchange_unrealized": 11.0,
                "stop_loss_price": 95.0,
                "take_profit_price": 125.0,
            },
        }
    ]
    assert fallback_calls[0]["reference_price"] == 111.0


@pytest.mark.asyncio
async def test_sync_service_missing_protection_uses_reanchored_prices_over_stale_local(
    monkeypatch: pytest.MonkeyPatch,
):
    local_position = SimpleNamespace(
        id=5474,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="YB/USDT",
        side="short",
        is_open=True,
        quantity=1797.0,
        entry_price=0.0666,
        current_price=0.0456,
        unrealized_pnl=0.0,
        stop_loss_price=0.06882,
        take_profit_price=0.06479,
        entry_exchange_order_id=None,
    )
    sync_calls: list[dict[str, Any]] = []
    fallback_calls: list[dict[str, Any]] = []

    class FakePaperOKX:
        async def get_positions_strict(self):
            return [
                {
                    "symbol": "YB/USDT",
                    "side": "short",
                    "contracts": "-1797",
                    "contractSize": "1",
                    "entryPrice": "0.0666",
                    "markPrice": "0.0456",
                    "unrealizedPnl": "37.737",
                    "info": {
                        "instId": "YB-USDT-SWAP",
                        "posSide": "net",
                        "pos": "-1797",
                    },
                }
            ]

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [local_position]

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    async def protection_map(_paper_okx, _exchange_positions):
        return {}

    async def fallback_protection(_session, **kwargs):
        fallback_calls.append(kwargs)
        return {
            "stop_loss_price": 0.04712,
            "take_profit_price": 0.04436072072072072,
            "source": "exact_order_reanchored_dynamic_protection",
            "reanchored_from_stale_submission": True,
        }

    def sync_snapshot(positions, **kwargs):
        sync_calls.append({"positions": positions, "kwargs": kwargs})
        return True

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    service = OkxSyncService(
        symbol_normalizer=normalize_trading_symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=sync_snapshot,
        datetime_from_ms_parser=lambda _timestamp_ms: datetime.now(UTC),
        **_noop_reconcile_close_boundaries(),
    )
    service._start_pending_position_protection_rebalance = lambda _executor: False

    result = await service.reconcile_exchange_positions()

    assert fallback_calls[0]["reference_price"] == 0.0456
    assert sync_calls[0]["kwargs"]["stop_loss_price"] == pytest.approx(0.04712)
    assert sync_calls[0]["kwargs"]["take_profit_price"] == pytest.approx(
        0.04436072072072072
    )
    assert service._pending_position_protection_plans[("YB/USDT", "short")] == {
        "stop_loss_price": pytest.approx(0.04712),
        "take_profit_price": pytest.approx(0.04436072072072072),
        "okx_position_side": "net",
        "source": "exact_order_reanchored_dynamic_protection",
    }
    assert result[0]["kind"] == "snapshot_update"


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_matches_okx_net_mode_position(
    monkeypatch: pytest.MonkeyPatch,
):
    local_position = SimpleNamespace(
        id=1706,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="SPK/USDT",
        side="short",
        is_open=True,
        quantity=100.0,
        entry_price=0.0179,
        current_price=0.01769,
        unrealized_pnl=0.0,
        stop_loss_price=None,
        take_profit_price=None,
    )
    sync_calls: list[dict[str, Any]] = []
    close_fill_calls: list[Any] = []

    class FakePaperOKX:
        async def get_positions_strict(self):
            return [
                {
                    "contractSize": 1.0,
                    "info": {
                        "instId": "SPK-USDT-SWAP",
                        "posSide": "net",
                        "pos": "-200",
                        "ctVal": "1",
                        "avgPx": "0.01785",
                        "markPx": "0.0177",
                        "last": "0.01762",
                        "upl": "0.0300000000000002",
                        "posId": "3688338318498172929",
                    },
                }
            ]

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [local_position]

    class FakeAccountRepository:
        def __init__(self, _session):
            pass

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    async def protection_map(_paper_okx, _exchange_positions):
        return {}

    async def fallback_protection(_session, **_kwargs):
        return {}

    def sync_snapshot(positions, **kwargs):
        sync_calls.append({"positions": positions, "kwargs": kwargs})
        positions[0].quantity = kwargs["exchange_quantity"]
        return True

    async def close_fill(pos):
        close_fill_calls.append(pos)
        return {}

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=normalize_trading_symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(
            (position.get("info") or {}).get("pos")
        ),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=sync_snapshot,
        datetime_from_ms_parser=lambda _timestamp_ms: datetime.now(UTC),
        exchange_close_fill_finder=close_fill,
        fresh_feature_vector_provider=lambda _symbol: None,
        market_value_reader=lambda source, key: getattr(source, key, None),
        entry_fee_provider=lambda *_args: 0.0,
        exchange_sync_close_decision_logger=lambda **_kwargs: None,
        trade_reflection_recorder=lambda *_args, **_kwargs: None,
        position_margin_calculator=lambda notional, leverage: notional / float(leverage or 1.0),
        memory_position_remover=lambda _model_name, _symbol, _side: None,
    ).reconcile_exchange_positions()

    assert close_fill_calls == []
    assert local_position.quantity == pytest.approx(200.0)
    assert sync_calls[0]["kwargs"]["exchange_quantity"] == pytest.approx(200.0)
    assert sync_calls[0]["kwargs"]["current_price"] == pytest.approx(0.0177)
    assert sync_calls[0]["kwargs"]["entry_price"] == pytest.approx(0.01785)
    assert result[0]["kind"] == "snapshot_update"
    assert result[0]["symbol"] == "SPK/USDT"
    assert result[0]["side"] == "short"
    assert result[0]["quantity"] == pytest.approx(200.0)


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_records_exchange_quantity_reduction(
    monkeypatch: pytest.MonkeyPatch,
):
    created_at = datetime(2026, 6, 24, 5, 20, tzinfo=UTC)
    closed_at = datetime(2026, 6, 24, 5, 26, tzinfo=UTC)
    local_position = SimpleNamespace(
        id=31,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="USAR/USDT",
        side="long",
        is_open=True,
        entry_price=2.31,
        current_price=2.44,
        quantity=16.0,
        leverage=6.0,
        unrealized_pnl=2.08,
        realized_pnl=0.0,
        stop_loss_price=2.0,
        take_profit_price=4.2,
        created_at=created_at,
        closed_at=None,
    )
    closed_positions: list[Any] = []
    created_orders: list[dict[str, Any]] = []
    balance_updates: list[tuple[str, float, float]] = []
    trade_results: list[tuple[str, bool]] = []
    decision_logs: list[dict[str, Any]] = []
    reflection_calls: list[dict[str, Any]] = []
    close_fill_probes: list[Any] = []
    protection_rebalances: list[dict[str, Any]] = []

    class FakeScalarResult:
        def scalar_one_or_none(self):
            return None

    class FakeSession:
        async def execute(self, _statement):
            return FakeScalarResult()

    class FakePaperOKX:
        async def get_positions_strict(self):
            return [
                {
                    "symbol": "USAR/USDT",
                    "side": "long",
                    "contracts": "6",
                    "contractSize": "1",
                    "entryPrice": "2.31",
                    "markPrice": "4.05",
                    "leverage": "6",
                    "unrealizedPnl": "10.44",
                }
            ]

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [local_position]

        async def open_position(self, payload):
            closed_position = SimpleNamespace(id=99, **payload)
            closed_positions.append(closed_position)
            return closed_position

        async def create_order(self, payload):
            created_orders.append(payload)

    class FakeAccountRepository:
        def __init__(self, _session):
            pass

        async def update_balance(self, model_name, amount, realized_pnl):
            balance_updates.append((model_name, amount, realized_pnl))

        async def record_trade_result(self, model_name, is_win):
            trade_results.append((model_name, is_win))

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    async def protection_map(_paper_okx, _exchange_positions):
        return {
            ("USAR/USDT", "long"): {
                "contracts": "16",
                "protection_orders": [
                    {
                        "symbol": "USAR/USDT",
                        "position_side": "long",
                        "contracts": "16",
                    }
                ],
            }
        }

    async def fallback_protection(_session, **_kwargs):
        return {}

    def sync_snapshot(positions, **_kwargs):
        positions[0].quantity = 6.0
        return True

    async def close_fill(pos):
        close_fill_probes.append(pos)
        return {
            "order_id": "usar-close-10",
            "price": 3.85,
            "fee": 0.02,
            "quantity": 10.0,
            "timestamp": closed_at,
        }

    async def entry_fee(_session, _pos, close_qty):
        assert close_qty == 10.0
        return 0.01

    async def log_close_decision(**kwargs):
        decision_logs.append(kwargs)
        return 909

    async def record_reflection(_session, pos, **kwargs):
        reflection_calls.append({"pos": pos, "kwargs": kwargs})

    def position_margin(notional, leverage):
        return notional / leverage

    async def rebalance_protection(_executor, **kwargs):
        protection_rebalances.append(kwargs)
        return {
            "status": "repaired",
            "verified": True,
            "applied_actions": [{"action": "amend_size"}],
        }

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)
    monkeypatch.setattr(
        sync_module,
        "rebalance_current_position_protection",
        rebalance_protection,
    )

    result = await OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=sync_snapshot,
        datetime_from_ms_parser=lambda _timestamp_ms: datetime.now(UTC),
        exchange_close_fill_finder=close_fill,
        fresh_feature_vector_provider=lambda _symbol: None,
        market_value_reader=lambda source, key: getattr(source, key, None),
        entry_fee_provider=entry_fee,
        exchange_sync_close_decision_logger=log_close_decision,
        trade_reflection_recorder=record_reflection,
        position_margin_calculator=position_margin,
        memory_position_remover=lambda _model_name, _symbol, _side: None,
    ).reconcile_exchange_positions()

    assert close_fill_probes[0].symbol == "USAR/USDT"
    assert close_fill_probes[0].side == "long"
    assert close_fill_probes[0].quantity == 10.0
    assert local_position.quantity == 6.0
    assert len(closed_positions) == 1
    closed = closed_positions[0]
    assert closed.quantity == 10.0
    assert closed.entry_price == 2.31
    assert closed.current_price == 3.85
    assert closed.realized_pnl == pytest.approx(15.37)
    assert closed.closed_at == closed_at
    assert closed.okx_inst_id == "USAR-USDT-SWAP"
    assert closed.close_exchange_order_id == "usar-close-10"
    assert decision_logs[0]["position_size_pct"] == pytest.approx(10.0 / 16.0)
    assert decision_logs[0]["close_fill"]["partial_reduction"] is True
    assert decision_logs[0]["close_fill"]["order_id"] == "usar-close-10"
    assert reflection_calls[0]["kwargs"]["source"] == "okx_reconcile"
    assert len(created_orders) == 1
    assert created_orders[0]["model_name"] == "ensemble_trader"
    assert created_orders[0]["execution_mode"] == "paper"
    assert created_orders[0]["symbol"] == "USAR/USDT"
    assert created_orders[0]["side"] == "sell"
    assert created_orders[0]["order_type"] == "market"
    assert created_orders[0]["quantity"] == 10.0
    assert created_orders[0]["price"] == 3.85
    assert created_orders[0]["status"] == OrderStatus.FILLED.value
    assert created_orders[0]["fee"] == 0.02
    assert created_orders[0]["decision_id"] == 909
    assert created_orders[0]["exchange_order_id"] == "usar-close-10"
    assert created_orders[0]["filled_at"] == closed_at
    assert created_orders[0]["okx_inst_id"] == "USAR-USDT-SWAP"
    assert created_orders[0]["okx_state"] == "filled"
    assert created_orders[0]["okx_sync_status"] == "okx_confirmed"
    assert isinstance(created_orders[0]["okx_synced_at"], datetime)
    assert balance_updates == []
    assert trade_results == []
    assert result[0]["kind"] == "quantity_reduction_closed_slice"
    assert result[0]["source"] == "okx_authoritative_current_position"
    assert result[0]["quantity"] == 10.0
    assert result[0]["remaining_quantity"] == 6.0
    assert result[0]["exchange_order_id"] == "usar-close-10"
    assert protection_rebalances == [
        {
            "symbol": "USAR/USDT",
            "side": "long",
            "observation_window": "post_okx_authoritative_position_reconcile",
        }
    ]
    assert result[-1] == {
        "kind": "current_position_protection_rebalanced",
        "source": "okx_authoritative_current_position",
        "symbol": "USAR/USDT",
        "side": "long",
        "status": "repaired",
        "verified": True,
        "applied_action_count": 1,
        "requires_attention": False,
    }


@pytest.mark.asyncio
async def test_sync_service_retries_failed_position_protection_rebalance(
    monkeypatch: pytest.MonkeyPatch,
):
    calls = 0

    async def rebalance_protection(_executor, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary OKX public instrument failure")
        return {"status": "already_exact", "verified": True, "applied_actions": []}

    monkeypatch.setattr(
        sync_module,
        "rebalance_current_position_protection",
        rebalance_protection,
    )
    service = OkxSyncService()
    key = ("ETH/USDT", "long")
    service._pending_position_protection_rebalance_keys.add(key)

    first = await service._rebalance_pending_position_protection(object())
    second = await service._rebalance_pending_position_protection(object())
    service._position_protection_rebalance_retry_at[key] = 0.0
    third = await service._rebalance_pending_position_protection(object())

    assert first[0]["kind"] == "current_position_protection_rebalance_failed"
    assert first[0]["requires_attention"] is True
    assert first[0]["retry_after_seconds"] == 60.0
    assert second[0]["kind"] == "current_position_protection_rebalance_deferred"
    assert second[0]["status"] == "retry_backoff"
    assert third[0]["kind"] == "current_position_protection_rebalanced"
    assert third[0]["status"] == "already_exact"
    assert key not in service._pending_position_protection_rebalance_keys


@pytest.mark.asyncio
async def test_sync_service_runs_position_protection_rebalance_outside_sync_deadline(
    monkeypatch: pytest.MonkeyPatch,
):
    started = asyncio.Event()
    release = asyncio.Event()

    async def rebalance_protection(_executor, **_kwargs):
        started.set()
        await release.wait()
        return {"status": "already_exact", "verified": True, "applied_actions": []}

    monkeypatch.setattr(
        sync_module,
        "rebalance_current_position_protection",
        rebalance_protection,
    )
    service = OkxSyncService()
    key = ("BTC/USDT", "short")
    service._pending_position_protection_rebalance_keys.add(key)

    assert service._start_pending_position_protection_rebalance(object()) is True
    await asyncio.wait_for(started.wait(), timeout=0.2)
    task = service._position_protection_rebalance_task
    assert task is not None
    assert task.done() is False
    assert service._start_pending_position_protection_rebalance(object()) is False

    release.set()
    await asyncio.wait_for(task, timeout=0.2)
    await asyncio.sleep(0)

    assert key not in service._pending_position_protection_rebalance_keys
    assert service._position_protection_rebalance_task is None


@pytest.mark.asyncio
async def test_sync_service_quantity_reduction_uses_close_fill_inst_id_over_local_alias():
    created_at = datetime(2026, 6, 24, 5, 20, tzinfo=UTC)
    local_position = SimpleNamespace(
        id=41,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="SAHARA/USDT",
        side="long",
        is_open=True,
        entry_price=0.012,
        current_price=0.013,
        quantity=6.0,
        leverage=3.0,
        unrealized_pnl=0.0,
        realized_pnl=0.0,
        stop_loss_price=0.01,
        take_profit_price=0.02,
        created_at=created_at,
        closed_at=None,
    )
    closed_positions: list[Any] = []
    created_orders: list[dict[str, Any]] = []

    class FakeScalarResult:
        def scalar_one_or_none(self):
            return None

    class FakeSession:
        async def execute(self, _statement):
            return FakeScalarResult()

    class FakeTradeRepository:
        async def open_position(self, payload):
            closed_position = SimpleNamespace(id=199, **payload)
            closed_positions.append(closed_position)
            return closed_position

        async def create_order(self, payload):
            created_orders.append(payload)

    async def log_close_decision(**_kwargs):
        return 991

    async def record_reflection(*_args, **_kwargs):
        return None

    async def entry_fee(*_args):
        return 0.0

    result = await OkxSyncService()._record_exchange_quantity_reduction(
        session=FakeSession(),
        trade_repo=FakeTradeRepository(),
        positions=[local_position],
        quantity_before_by_id={41: 10.0},
        exchange_quantity=6.0,
        exit_price=0.013,
        close_fill={
            "order_id": "spk-close-4",
            "price": 0.013,
            "fee": 0.001,
            "quantity": 4.0,
            "timestamp": datetime(2026, 6, 24, 5, 26, tzinfo=UTC),
            "order_info": {"instId": "SPK-USDT-SWAP", "ordId": "spk-close-4"},
        },
        entry_fee_for_position=entry_fee,
        log_exchange_sync_close_decision=log_close_decision,
        record_trade_reflection=record_reflection,
        calculate_position_margin=lambda notional, leverage: notional / float(leverage or 1.0),
    )

    assert closed_positions[0].symbol == "SPK/USDT"
    assert closed_positions[0].okx_inst_id == "SPK-USDT-SWAP"
    assert created_orders[0]["symbol"] == "SPK/USDT"
    assert created_orders[0]["exchange_order_id"] == "spk-close-4"
    assert result[0]["symbol"] == "SPK/USDT"


@pytest.mark.asyncio
async def test_sync_service_does_not_record_quantity_reduction_without_close_fill():
    pos = SimpleNamespace(
        id=1700,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="LAB/USDT",
        side="long",
        entry_price=16.865555555555556,
        current_price=18.0,
        quantity=0.9,
        leverage=3.0,
        realized_pnl=0.0,
        stop_loss_price=14.3,
        take_profit_price=22.463,
        created_at=datetime(2026, 6, 25, 9, 50, tzinfo=UTC),
        closed_at=None,
    )
    opened_positions: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []

    class FakeTradeRepository:
        async def open_position(self, payload):
            opened_positions.append(payload)
            return SimpleNamespace(id=1701, **payload)

        async def create_order(self, payload):
            orders.append(payload)

    result = await OkxSyncService()._record_exchange_quantity_reduction(
        session=object(),
        trade_repo=FakeTradeRepository(),
        positions=[pos],
        quantity_before_by_id={1700: 9.0},
        exchange_quantity=0.9,
        exit_price=18.0,
        close_fill=None,
        entry_fee_for_position=lambda *_args: 0.0,
        log_exchange_sync_close_decision=lambda **_kwargs: None,
        record_trade_reflection=lambda *_args, **_kwargs: None,
        calculate_position_margin=lambda notional, leverage: notional / float(leverage or 1.0),
    )

    assert result == []
    assert opened_positions == []
    assert orders == []


@pytest.mark.asyncio
async def test_sync_service_does_not_record_full_close_as_partial_reduction():
    position = SimpleNamespace(
        id=1800,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="FIL/USDT",
        side="long",
        entry_price=0.73,
        current_price=0.73,
        quantity=0.0,
        leverage=1.0,
        realized_pnl=0.0,
        created_at=datetime(2026, 7, 19, 10, 20, tzinfo=UTC),
        closed_at=None,
    )
    opened_positions: list[dict[str, Any]] = []

    class FakeTradeRepository:
        async def open_position(self, payload):
            opened_positions.append(payload)
            return SimpleNamespace(id=1801, **payload)

    result = await OkxSyncService()._record_exchange_quantity_reduction(
        session=object(),
        trade_repo=FakeTradeRepository(),
        positions=[position],
        quantity_before_by_id={1800: 537.5},
        exchange_quantity=0.0,
        exit_price=0.7322,
        close_fill={
            "order_id": "fil-close",
            "price": 0.7322,
            "fee": 0.196,
            "quantity": 537.5,
            "timestamp": datetime(2026, 7, 19, 10, 31, tzinfo=UTC),
        },
        entry_fee_for_position=lambda *_args: 0.0,
        log_exchange_sync_close_decision=lambda **_kwargs: None,
        record_trade_reflection=lambda *_args, **_kwargs: None,
        calculate_position_margin=lambda notional, leverage: notional / float(leverage or 1.0),
    )

    assert result == []
    assert opened_positions == []


@pytest.mark.asyncio
async def test_sync_service_does_not_reopen_closed_position_during_entry_persistence_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    recent_order = SimpleNamespace(
        model_name="ensemble_trader",
        exchange_order_id="new-pepe-entry",
        status=OrderStatus.FILLED.value,
        quantity=7_000_000.0,
        price=0.000002781,
        filled_at=now,
        created_at=now,
    )
    unrelated_closed_position = SimpleNamespace(
        id=5183,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="PEPE/USDT",
        side="long",
        is_open=False,
        entry_exchange_order_id="old-pepe-entry",
        close_exchange_order_id="old-pepe-close",
        closed_at=now - timedelta(hours=12),
    )
    opened_positions: list[dict[str, Any]] = []

    class FakeScalarResult:
        def __init__(self, value: Any) -> None:
            self.value = value

        def scalar_one_or_none(self) -> Any:
            return self.value

    class FakeSession:
        async def execute(self, statement: Any) -> FakeScalarResult:
            entity = statement.column_descriptions[0].get("entity")
            if entity is sync_module.Order:
                return FakeScalarResult(recent_order)
            if entity is sync_module.Position:
                return FakeScalarResult(unrelated_closed_position)
            raise AssertionError(f"unexpected reconciliation query: {statement}")

    class FakePaperOKX:
        async def get_positions_strict(self) -> list[dict[str, Any]]:
            return [
                {
                    "symbol": "PEPE/USDT:USDT",
                    "side": "long",
                    "contracts": 7_000_000.0,
                    "contractSize": 1.0,
                    "entryPrice": 0.000002781,
                    "markPrice": 0.00000279,
                    "info": {"instId": "PEPE-USDT-SWAP", "pos": "7000000"},
                }
            ]

    class FakeTradeRepository:
        def __init__(self, _session: Any) -> None:
            pass

        async def get_open_positions(self) -> list[Any]:
            return []

        async def open_position(self, payload: dict[str, Any]) -> None:
            opened_positions.append(payload)

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    async def protection_map(
        _paper_okx: Any,
        _exchange_positions: list[dict[str, Any]],
    ) -> dict[tuple[str, str], dict[str, Any]]:
        return {}

    async def fallback_protection(_session: Any, **_kwargs: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=normalize_trading_symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
        datetime_from_ms_parser=lambda _timestamp_ms: now,
        **_noop_reconcile_close_boundaries(),
    ).reconcile_exchange_positions()

    assert result == []
    assert unrelated_closed_position.is_open is False
    assert unrelated_closed_position.close_exchange_order_id == "old-pepe-close"
    assert opened_positions == []


@pytest.mark.asyncio
async def test_sync_service_does_not_link_stale_prior_lifecycle_entry_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    stale_order = SimpleNamespace(
        model_name="ensemble_trader",
        exchange_order_id="old-bome-entry",
        status=OrderStatus.FILLED.value,
        okx_sync_status="okx_only_backfilled",
        quantity=282_000.0,
        price=0.000629,
        filled_at=now - timedelta(days=4),
        created_at=now - timedelta(days=4),
    )
    opened_positions: list[dict[str, Any]] = []

    class FakeScalarResult:
        def scalar_one_or_none(self) -> Any:
            return stale_order

    class FakeSession:
        async def execute(self, _statement: Any) -> FakeScalarResult:
            return FakeScalarResult()

    class FakePaperOKX:
        async def get_positions_strict(self) -> list[dict[str, Any]]:
            return [
                {
                    "symbol": "BOME/USDT:USDT",
                    "side": "short",
                    "contracts": 295.0,
                    "contractSize": 1000.0,
                    "entryPrice": 0.000566,
                    "markPrice": 0.000567,
                    "timestamp": str(int((now + timedelta(hours=12)).timestamp() * 1000)),
                    "info": {
                        "instId": "BOME-USDT-SWAP",
                        "pos": "295",
                        "cTime": str(int(now.timestamp() * 1000)),
                    },
                }
            ]

    class FakeTradeRepository:
        def __init__(self, _session: Any) -> None:
            pass

        async def get_open_positions(self) -> list[Any]:
            return []

        async def open_position(self, payload: dict[str, Any]) -> None:
            opened_positions.append(payload)

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    async def protection_map(
        _paper_okx: Any,
        _exchange_positions: list[dict[str, Any]],
    ) -> dict[tuple[str, str], dict[str, Any]]:
        return {}

    async def fallback_protection(_session: Any, **_kwargs: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=normalize_trading_symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
        datetime_from_ms_parser=lambda _timestamp_ms: now + timedelta(hours=12),
        **_noop_reconcile_close_boundaries(),
    ).reconcile_exchange_positions()

    assert result == []
    assert opened_positions == []


@pytest.mark.asyncio
async def test_sync_service_reanchors_stale_open_position_entry_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    stale_order = SimpleNamespace(
        exchange_order_id="old-bome-entry",
        status=OrderStatus.FILLED.value,
        okx_sync_status="okx_only_backfilled",
        price=0.000629,
        filled_at=now - timedelta(days=4),
        created_at=now - timedelta(days=4),
    )
    current_order = SimpleNamespace(
        exchange_order_id="current-bome-entry",
        status=OrderStatus.FILLED.value,
        okx_sync_status="okx_only_backfilled",
        price=0.000566,
        filled_at=now - timedelta(seconds=30),
        created_at=now - timedelta(seconds=30),
    )
    local_position = SimpleNamespace(
        id=5837,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="BOME/USDT",
        side="short",
        is_open=True,
        quantity=295_000.0,
        entry_price=0.000566,
        current_price=0.000567,
        unrealized_pnl=-0.295,
        stop_loss_price=0.00058,
        take_profit_price=0.00054,
        entry_exchange_order_id="old-bome-entry",
    )

    class FakeScalarResult:
        def __init__(self, value: Any) -> None:
            self.value = value

        def scalar_one_or_none(self) -> Any:
            return self.value

    class FakeSession:
        def __init__(self) -> None:
            self.results = [stale_order, current_order]

        async def execute(self, _statement: Any) -> FakeScalarResult:
            return FakeScalarResult(self.results.pop(0))

    class FakePaperOKX:
        async def get_positions_strict(self) -> list[dict[str, Any]]:
            return [
                {
                    "symbol": "BOME/USDT:USDT",
                    "side": "short",
                    "contracts": 295.0,
                    "contractSize": 1000.0,
                    "entryPrice": 0.000566,
                    "markPrice": 0.000567,
                    "timestamp": str(int((now + timedelta(hours=12)).timestamp() * 1000)),
                    "info": {
                        "instId": "BOME-USDT-SWAP",
                        "pos": "295",
                        "cTime": str(int(now.timestamp() * 1000)),
                    },
                }
            ]

    class FakeTradeRepository:
        def __init__(self, _session: Any) -> None:
            pass

        async def get_open_positions(self) -> list[Any]:
            return [local_position]

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    async def protection_map(
        _paper_okx: Any,
        _exchange_positions: list[dict[str, Any]],
    ) -> None:
        return None

    async def fallback_protection(_session: Any, **_kwargs: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=normalize_trading_symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
        datetime_from_ms_parser=lambda _timestamp_ms: now + timedelta(hours=12),
        **_noop_reconcile_close_boundaries(),
    ).reconcile_exchange_positions()

    assert local_position.entry_exchange_order_id == "current-bome-entry"
    assert result == [
        {
            "kind": "current_position_entry_order_reanchored",
            "source": "okx_authoritative_current_position",
            "position_id": 5837,
            "symbol": "BOME/USDT",
            "side": "short",
            "previous_entry_exchange_order_ids": ["old-bome-entry"],
            "entry_exchange_order_id": "current-bome-entry",
            "note": (
                "The local open position entry link was re-anchored to the "
                "OKX-confirmed order for the current position lifecycle."
            ),
        }
    ]


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_uses_injected_datetime_parser(
    monkeypatch: pytest.MonkeyPatch,
):
    parsed_at = datetime(2026, 6, 8, 12, 0, tzinfo=UTC)
    parser_calls: list[Any] = []
    opened_positions: list[dict[str, Any]] = []
    order = SimpleNamespace(
        model_name="ensemble_trader",
        exchange_order_id="entry-order-1",
        status=OrderStatus.OPEN.value,
        quantity=None,
        price=None,
        filled_at=None,
    )

    class FakeScalarResult:
        def __init__(self, value):
            self.value = value

        def scalar_one_or_none(self):
            return self.value

    class FakeSession:
        def __init__(self):
            self.results = [order, None]

        async def execute(self, _stmt):
            return FakeScalarResult(self.results.pop(0))

    class FakePaperOKX:
        async def get_positions_strict(self):
            return [
                {
                    "symbol": "BTC/USDT",
                    "side": "long",
                    "contracts": "2",
                    "contractSize": "0.5",
                    "entryPrice": "100",
                    "markPrice": "111",
                    "leverage": "3",
                    "unrealizedPnl": "11",
                    "timestamp": "1770379200000",
                }
            ]

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return []

        async def open_position(self, payload):
            opened_positions.append(payload)

    class FakeAccountRepository:
        def __init__(self, _session):
            pass

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    async def protection_map(_paper_okx, _exchange_positions):
        return {}

    async def fallback_protection(_session, **_kwargs):
        return {
            "stop_loss_price": 95.0,
            "take_profit_price": 125.0,
        }

    def datetime_from_ms(timestamp_ms):
        parser_calls.append(timestamp_ms)
        return parsed_at

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(position),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
        datetime_from_ms_parser=datetime_from_ms,
        **_noop_reconcile_close_boundaries(),
    ).reconcile_exchange_positions()

    assert parser_calls == ["1770379200000"]
    assert order.status == OrderStatus.FILLED.value
    assert order.quantity == 1.0
    assert order.price == 100.0
    assert order.filled_at == parsed_at
    assert opened_positions == [
        {
            "model_name": "ensemble_trader",
            "execution_mode": "paper",
            "symbol": "BTC/USDT",
            "side": "long",
            "quantity": 1.0,
            "entry_price": 100.0,
            "current_price": 111.0,
            "leverage": 3.0,
            "unrealized_pnl": 11.0,
            "realized_pnl": 0.0,
            "stop_loss_price": 95.0,
            "take_profit_price": 125.0,
            "okx_inst_id": "BTC-USDT-SWAP",
            "entry_exchange_order_id": "entry-order-1",
        }
    ]
    assert result == [
        {
            "kind": "created_missing_local_position",
            "source": "okx_authoritative_current_position",
            "model_name": "ensemble_trader",
            "symbol": "BTC/USDT",
            "side": "long",
            "entry_price": 100.0,
            "exchange_order_id": "entry-order-1",
            "note": "OKX 已有持仓但本地缺失，已按执行订单补回持仓记录。",
        }
    ]


@pytest.mark.asyncio
async def test_sync_service_created_missing_position_uses_okx_inst_id_over_alias(
    monkeypatch: pytest.MonkeyPatch,
):
    opened_positions: list[dict[str, Any]] = []
    order = SimpleNamespace(
        model_name="ensemble_trader",
        exchange_order_id="spk-entry-1",
        status=OrderStatus.OPEN.value,
        quantity=None,
        price=None,
        filled_at=None,
    )

    class FakeScalarResult:
        def __init__(self, value):
            self.value = value

        def scalar_one_or_none(self):
            return self.value

    class FakeSession:
        def __init__(self):
            self.results = [order, None]

        async def execute(self, _stmt):
            return FakeScalarResult(self.results.pop(0))

    class FakePaperOKX:
        async def get_positions_strict(self):
            return [
                {
                    "symbol": "SAHARA/USDT:USDT",
                    "contractSize": 1.0,
                    "info": {
                        "instId": "SPK-USDT-SWAP",
                        "posSide": "long",
                        "pos": "10",
                        "ctVal": "1",
                        "avgPx": "0.012",
                        "markPx": "0.013",
                        "upl": "0.01",
                        "cTime": "1770379200000",
                    },
                }
            ]

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return []

        async def open_position(self, payload):
            opened_positions.append(payload)

    class FakeAccountRepository:
        def __init__(self, _session):
            pass

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    async def protection_map(_paper_okx, _positions):
        return {}

    async def fallback_protection(_session, **_kwargs):
        return {}

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=normalize_trading_symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position: bool(
            (position.get("info") or {}).get("pos")
        ),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
        datetime_from_ms_parser=lambda _timestamp_ms: datetime(2026, 6, 8, 12, 0, tzinfo=UTC),
        **_noop_reconcile_close_boundaries(),
    ).reconcile_exchange_positions()

    assert opened_positions[0]["symbol"] == "SPK/USDT"
    assert opened_positions[0]["okx_inst_id"] == "SPK-USDT-SWAP"
    assert result[0]["symbol"] == "SPK/USDT"


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_uses_injected_close_boundaries(
    monkeypatch: pytest.MonkeyPatch,
):
    closed_at = datetime(2026, 6, 8, 13, 0, tzinfo=UTC)
    position = SimpleNamespace(
        id=21,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="BTC/USDT",
        side="long",
        is_open=True,
        entry_price=100.0,
        current_price=105.0,
        quantity=2.0,
        leverage=4.0,
        unrealized_pnl=10.0,
        realized_pnl=0.0,
        created_at=datetime(2026, 6, 8, 12, 0, tzinfo=UTC),
        closed_at=None,
    )
    created_orders: list[dict[str, Any]] = []
    balance_updates: list[tuple[str, float, float]] = []
    trade_results: list[tuple[str, bool]] = []
    close_fill_calls: list[Any] = []
    entry_fee_calls: list[tuple[Any, Any, float]] = []
    decision_logs: list[dict[str, Any]] = []
    reflection_calls: list[dict[str, Any]] = []
    margin_calls: list[tuple[float, float | None]] = []
    removed_positions: list[tuple[str, str, str]] = []

    class FakeScalarResult:
        def scalar_one_or_none(self):
            return None

    class FakeSession:
        async def refresh(self, _position):
            return None

        async def execute(self, _stmt):
            return FakeScalarResult()

    class FakePaperOKX:
        async def get_positions_strict(self):
            return []

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [position]

        async def create_order(self, payload):
            created_orders.append(payload)

    class FakeAccountRepository:
        def __init__(self, _session):
            pass

        async def update_balance(self, model_name, amount, realized_pnl):
            balance_updates.append((model_name, amount, realized_pnl))

        async def record_trade_result(self, model_name, is_win):
            trade_results.append((model_name, is_win))

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    async def protection_map(_paper_okx, _exchange_positions):
        return {}

    async def fallback_protection(_session, **_kwargs):
        return {}

    async def close_fill(pos):
        close_fill_calls.append(pos)
        return {
            "order_id": "close-order-1",
            "price": 112.0,
            "fee": 0.5,
            "timestamp": closed_at,
        }

    async def entry_fee(session, pos, close_qty):
        entry_fee_calls.append((session, pos, close_qty))
        return 1.5

    async def log_close_decision(**kwargs):
        decision_logs.append(kwargs)
        return 42

    async def record_reflection(_session, pos, **kwargs):
        reflection_calls.append({"pos": pos, "kwargs": kwargs})

    def position_margin(notional, leverage):
        margin_calls.append((notional, leverage))
        return 50.0

    def remove_memory_position(model_name, symbol, side):
        removed_positions.append((model_name, symbol, side))

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position_payload: bool(position_payload),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
        datetime_from_ms_parser=lambda _timestamp_ms: datetime.now(UTC),
        exchange_close_fill_finder=close_fill,
        fresh_feature_vector_provider=lambda _symbol: None,
        market_value_reader=lambda source, key: getattr(source, key, None),
        entry_fee_provider=entry_fee,
        exchange_sync_close_decision_logger=log_close_decision,
        trade_reflection_recorder=record_reflection,
        position_margin_calculator=position_margin,
        memory_position_remover=remove_memory_position,
    ).reconcile_exchange_positions()

    assert close_fill_calls == [position]
    assert entry_fee_calls[0][1:] == (position, 2.0)
    assert decision_logs[0]["exit_price"] == 112.0
    assert decision_logs[0]["realized_pnl"] == 22.0
    assert reflection_calls[0]["kwargs"]["source"] == "okx_reconcile"
    assert margin_calls == [(200.0, 4.0)]
    assert balance_updates == []
    assert trade_results == []
    assert removed_positions == [("ensemble_trader", "BTC/USDT", "long")]
    assert position.is_open is False
    assert position.current_price == 112.0
    assert position.realized_pnl == 22.0
    assert created_orders[0]["decision_id"] == 42
    assert created_orders[0]["fee"] == 0.5
    assert result == [
        {
            "kind": "closed_from_okx_close_fill",
            "source": "okx_authoritative_current_position",
            "model_name": "ensemble_trader",
            "symbol": "BTC/USDT",
            "side": "long",
            "exit_price": 112.0,
            "realized_pnl": 22.0,
            "gross_pnl": 24.0,
            "fees": 2.0,
            "exchange_order_id": "close-order-1",
        }
    ]


@pytest.mark.asyncio
async def test_sync_service_reconcile_exchange_positions_does_not_estimate_missing_close_fill(
    monkeypatch: pytest.MonkeyPatch,
):
    position = SimpleNamespace(
        id=22,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="BTC/USDT",
        side="long",
        is_open=True,
        entry_price=100.0,
        current_price=104.0,
        quantity=2.0,
        leverage=4.0,
        unrealized_pnl=8.0,
        realized_pnl=0.0,
        created_at=datetime(2020, 1, 1, tzinfo=UTC),
        closed_at=None,
    )
    created_orders: list[dict[str, Any]] = []
    fresh_calls: list[str] = []
    market_value_calls: list[str] = []
    decision_logs: list[dict[str, Any]] = []

    class FakeSession:
        async def refresh(self, _position):
            return None

    class FakePaperOKX:
        async def get_positions_strict(self):
            return []

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [position]

        async def create_order(self, payload):
            created_orders.append(payload)

    class FakeAccountRepository:
        def __init__(self, _session):
            pass

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    async def protection_map(_paper_okx, _exchange_positions):
        return {}

    async def fallback_protection(_session, **_kwargs):
        return {}

    async def fresh_feature_vector(symbol):
        fresh_calls.append(symbol)
        return SimpleNamespace(current_price=115.0)

    def market_value(source, key):
        market_value_calls.append(key)
        return getattr(source, key, None)

    async def log_close_decision(**kwargs):
        decision_logs.append(kwargs)
        return 77

    async def no_close_fill(_position):
        return {}

    async def entry_fee(_session, _pos, _close_qty):
        return 1.0

    async def record_reflection(*_args, **_kwargs):
        return None

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    service = OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        exchange_position_open_checker=lambda position_payload: bool(position_payload),
        paper_okx_provider=lambda: FakePaperOKX(),
        exchange_protection_map_provider=protection_map,
        position_protection_fallback_provider=fallback_protection,
        local_position_snapshot_syncer=lambda _positions, **_kwargs: False,
        datetime_from_ms_parser=lambda _timestamp_ms: datetime.now(UTC),
        exchange_close_fill_finder=no_close_fill,
        fresh_feature_vector_provider=fresh_feature_vector,
        market_value_reader=market_value,
        entry_fee_provider=entry_fee,
        exchange_sync_close_decision_logger=log_close_decision,
        trade_reflection_recorder=record_reflection,
        position_margin_calculator=lambda _notional, _leverage: 0.0,
        memory_position_remover=lambda _model_name, _symbol, _side: None,
    )

    async def no_active_order(_position):
        return None

    service.active_exchange_order_for_local_position = no_active_order  # type: ignore[method-assign]
    result = await service.reconcile_exchange_positions()

    assert fresh_calls == []
    assert market_value_calls == []
    assert decision_logs == []
    assert created_orders == []
    assert position.is_open is False
    assert position.current_price == 104.0
    assert position.realized_pnl == 0.0
    assert position.unrealized_pnl == 0.0
    assert position.close_exchange_order_id == "okx_orphan_quarantine:22"
    assert result[0]["kind"] == "orphan_local_position_quarantined"
    assert result[0]["source"] == "okx_authoritative_current_position"
    assert result[0]["requires_attention"] is False
    assert result[0]["training_policy"] == "exclude_until_manual_trust"
    assert result[0]["exchange_order_id"] is None


@pytest.mark.asyncio
async def test_refresh_position_prices_fails_fast_without_peak_boundaries():
    service = OkxSyncService()

    with pytest.raises(RuntimeError, match="position_profit_peak_recorder"):
        await service.refresh_position_prices({})


@pytest.mark.asyncio
async def test_refresh_position_prices_uses_injected_profit_peak_boundaries(
    monkeypatch: pytest.MonkeyPatch,
):
    updated_prices: list[tuple[int, float, float]] = []
    account_updates: list[tuple[str, float]] = []
    peak_calls: list[dict[str, Any]] = []
    pruned_contexts: list[list[dict[str, Any]]] = []

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [
                SimpleNamespace(
                    id=7,
                    model_name="ensemble_trader",
                    symbol="BTC/USDT",
                    side="long",
                    entry_price=100.0,
                    current_price=100.0,
                    quantity=0.5,
                    created_at="created",
                )
            ]

        async def update_position_price(self, position_id, current_price, unrealized_pnl):
            updated_prices.append((position_id, current_price, unrealized_pnl))

    class FakeAccountRepository:
        def __init__(self, _session):
            pass

        async def update_unrealized_pnl(self, model_name, unrealized_pnl):
            account_updates.append((model_name, unrealized_pnl))

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    service = OkxSyncService(
        position_profit_peak_recorder=lambda **kwargs: peak_calls.append(kwargs),
        position_age_minutes_provider=lambda created_at: 12.5 if created_at else None,
        position_profit_peak_pruner=lambda open_context: pruned_contexts.append(open_context),
    )

    await service.refresh_position_prices({"BTC/USDT": SimpleNamespace(current_price=110.0)})

    assert updated_prices == [(7, 110.0, 5.0)]
    assert account_updates == []
    assert peak_calls[0]["symbol"] == "BTC/USDT"
    assert peak_calls[0]["unrealized_pnl"] == 5.0
    assert peak_calls[0]["hold_minutes"] == 12.5
    assert pruned_contexts[0][0]["symbol"] == "BTC/USDT"


@pytest.mark.asyncio
async def test_refresh_position_prices_batches_loaded_position_updates(
    monkeypatch: pytest.MonkeyPatch,
):
    batch_updates: list[list[tuple[int, float, float]]] = []
    position_write_lock = asyncio.Lock()

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [
                SimpleNamespace(
                    id=71,
                    model_name="ensemble_trader",
                    symbol="BTC/USDT",
                    side="long",
                    entry_price=100.0,
                    current_price=99.0,
                    quantity=0.5,
                    created_at="created",
                    is_open=True,
                ),
                SimpleNamespace(
                    id=72,
                    model_name="ensemble_trader",
                    symbol="ETH/USDT",
                    side="short",
                    entry_price=200.0,
                    current_price=201.0,
                    quantity=0.25,
                    created_at="created",
                    is_open=True,
                ),
            ]

        async def update_open_position_prices(self, updates):
            assert position_write_lock.locked()
            batch_updates.append(
                [
                    (pos.id, current_price, unrealized_pnl)
                    for pos, current_price, unrealized_pnl in updates
                ]
            )

        async def update_position_price(self, *_args):
            raise AssertionError("single-position update path should not be used")

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    service = OkxSyncService(
        exchange_reconcile_lock=position_write_lock,
        position_profit_peak_recorder=lambda **_kwargs: None,
        position_age_minutes_provider=lambda _created_at: 12.5,
        position_profit_peak_pruner=lambda _open_context: None,
    )

    result = await service.refresh_position_prices(
        {
            "BTC/USDT": SimpleNamespace(current_price=110.0),
            "ETH/USDT": SimpleNamespace(current_price=190.0),
        }
    )

    assert batch_updates == [[(71, 110.0, 5.0), (72, 190.0, 2.5)]]
    assert result["updated_position_count"] == 2
    assert result["persist_updates_ms"] >= 0
    assert position_write_lock.locked() is False


@pytest.mark.asyncio
async def test_refresh_position_prices_defers_while_reconciliation_owns_write_lock(
    monkeypatch: pytest.MonkeyPatch,
):
    position_write_lock = asyncio.Lock()
    await position_write_lock.acquire()
    session_opened = False

    @asynccontextmanager
    async def fake_session_ctx():
        nonlocal session_opened
        session_opened = True
        yield object()

    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)
    monkeypatch.setattr(sync_module, "POSITION_PRICE_REFRESH_WRITE_LOCK_WAIT_SECONDS", 0.01)
    service = OkxSyncService(
        exchange_reconcile_lock=position_write_lock,
        position_profit_peak_recorder=lambda **_kwargs: None,
        position_age_minutes_provider=lambda _created_at: 12.5,
        position_profit_peak_pruner=lambda _open_context: None,
    )

    try:
        result = await service.refresh_position_prices({})
    finally:
        position_write_lock.release()

    assert result["database_deferred"] == {
        "reason": "exchange_position_reconciliation_in_progress",
        "timeout_seconds": 0.01,
        "note": (
            "Price persistence was deferred to avoid concurrent writes with "
            "the authoritative position reconciliation transaction."
        ),
    }
    assert session_opened is False


@pytest.mark.asyncio
async def test_refresh_position_prices_fetches_active_and_paper_snapshots_concurrently(
    monkeypatch: pytest.MonkeyPatch,
):
    active_started = asyncio.Event()
    paper_started = asyncio.Event()
    active_saw_paper = False

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return []

    class ActiveOkx:
        async def get_positions_strict(self):
            nonlocal active_saw_paper
            active_started.set()
            await asyncio.wait_for(paper_started.wait(), timeout=0.1)
            active_saw_paper = True
            return []

    class PaperOkx:
        async def get_positions_strict(self):
            paper_started.set()
            await asyncio.wait_for(active_started.wait(), timeout=0.1)
            return []

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)
    service = OkxSyncService(
        active_okx_provider=ActiveOkx,
        paper_okx_provider=PaperOkx,
        position_profit_peak_recorder=lambda **_kwargs: None,
        position_age_minutes_provider=lambda _created_at: 12.5,
        position_profit_peak_pruner=lambda _open_context: None,
    )

    await service.refresh_position_prices({})

    assert active_saw_paper is True


@pytest.mark.asyncio
async def test_refresh_position_prices_does_not_wait_for_slow_cancellation_cleanup(
    monkeypatch: pytest.MonkeyPatch,
):
    cancellation_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_finished = asyncio.Event()

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return []

    class StubbornOkx:
        async def get_positions_strict(self):
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancellation_started.set()
                await release_cleanup.wait()
            finally:
                cleanup_finished.set()
            return []

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)
    monkeypatch.setattr(
        sync_module,
        "POSITION_PRICE_REFRESH_EXCHANGE_TIMEOUT_SECONDS",
        0.01,
    )
    service = OkxSyncService(
        active_okx_provider=StubbornOkx,
        position_profit_peak_recorder=lambda **_kwargs: None,
        position_age_minutes_provider=lambda _created_at: 12.5,
        position_profit_peak_pruner=lambda _open_context: None,
    )

    started = asyncio.get_running_loop().time()
    result = await service.refresh_position_prices({})
    elapsed = asyncio.get_running_loop().time() - started

    assert result["exchange_snapshot_count"] == 0
    assert cancellation_started.is_set()
    assert elapsed < 0.2

    release_cleanup.set()
    await asyncio.wait_for(cleanup_finished.wait(), timeout=0.2)


@pytest.mark.asyncio
async def test_refresh_position_prices_defers_database_write_when_pool_is_busy(
    monkeypatch: pytest.MonkeyPatch,
):
    rollback_calls = 0

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            await asyncio.sleep(0.05)
            return []

    class FakeSession:
        async def rollback(self):
            nonlocal rollback_calls
            rollback_calls += 1

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)
    monkeypatch.setattr(sync_module, "POSITION_PRICE_REFRESH_DB_LOAD_TIMEOUT_SECONDS", 0.01)
    service = OkxSyncService(
        position_profit_peak_recorder=lambda **_kwargs: None,
        position_age_minutes_provider=lambda _created_at: 12.5,
        position_profit_peak_pruner=lambda _open_context: None,
    )

    result = await service.refresh_position_prices({})

    assert result["database_deferred"]["reason"] == (
        "connection_pool_or_open_position_query_timeout"
    )
    assert result["database_deferred"]["timeout_seconds"] == 0.01
    assert rollback_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("snapshot_age_seconds", [None, 0.0, 31.0])
async def test_refresh_position_prices_prefers_okx_position_mark_and_upl(
    monkeypatch: pytest.MonkeyPatch,
    snapshot_age_seconds: float | None,
):
    updated_prices: list[tuple[int, float, float]] = []
    peak_calls: list[dict[str, Any]] = []
    fetch_count = 0

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [
                SimpleNamespace(
                    id=17,
                    model_name="ensemble_trader",
                    symbol="LAB/USDT",
                    side="long",
                    entry_price=16.865555555555556,
                    current_price=17.32,
                    quantity=0.9,
                    created_at="created",
                )
            ]

        async def update_position_price(self, position_id, current_price, unrealized_pnl):
            updated_prices.append((position_id, current_price, unrealized_pnl))

    class FakeAccountRepository:
        def __init__(self, _session):
            pass

        async def update_unrealized_pnl(self, _model_name, _unrealized_pnl):
            pass

    class FakePaperOkx:
        async def get_positions_strict(self):
            nonlocal fetch_count
            fetch_count += 1
            return [
                {
                    "symbol": "LAB-USDT-SWAP",
                    "side": "long",
                    "contracts": 9.0,
                    "markPrice": 18.192,
                    "entryPrice": 16.865555555555556,
                    "unrealizedPnl": 1.1937999999999998,
                    "info": {
                        "instId": "LAB-USDT-SWAP",
                        "pos": "9",
                        "avgPx": "16.8655555555555556",
                        "markPx": "18.192",
                        "last": "17.32",
                        "upl": "1.1937999999999998",
                    },
                }
            ]

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    executor = FakePaperOkx()
    service = OkxSyncService(
        paper_okx_provider=lambda: executor,
        symbol_normalizer=normalize_trading_symbol,
        position_profit_peak_recorder=lambda **kwargs: peak_calls.append(kwargs),
        position_age_minutes_provider=lambda created_at: 12.5 if created_at else None,
        position_profit_peak_pruner=lambda _open_context: None,
    )
    if snapshot_age_seconds is not None:
        service._remember_authoritative_position_snapshot(
            "paper", executor, await executor.get_positions_strict(),
        )
        key = ("paper", id(executor))
        cached_at, rows = service._authoritative_position_snapshots[key]
        service._authoritative_position_snapshots[key] = (cached_at - snapshot_age_seconds, rows)
        fetch_count = 0

    await service.refresh_position_prices({"LAB/USDT": SimpleNamespace(current_price=17.32)})

    assert updated_prices == [(17, pytest.approx(18.192), pytest.approx(1.1938))]
    assert peak_calls[0]["current_price"] == pytest.approx(18.192)
    assert peak_calls[0]["unrealized_pnl"] == pytest.approx(1.1938)
    assert fetch_count == (0 if snapshot_age_seconds == 0.0 else 1)


@pytest.mark.asyncio
async def test_refresh_position_prices_uses_current_mode_okx_without_cross_mode_pollution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    updated_prices: list[tuple[int, float, float]] = []

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_open_positions(self):
            return [
                SimpleNamespace(
                    id=21,
                    model_name="ensemble_trader",
                    execution_mode="live",
                    symbol="ETH/USDT",
                    side="short",
                    entry_price=100.0,
                    current_price=99.0,
                    quantity=2.0,
                    created_at="created-live",
                ),
                SimpleNamespace(
                    id=22,
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="ETH/USDT",
                    side="short",
                    entry_price=100.0,
                    current_price=99.0,
                    quantity=2.0,
                    created_at="created-paper",
                ),
            ]

        async def update_position_price(self, position_id, current_price, unrealized_pnl):
            updated_prices.append((position_id, current_price, unrealized_pnl))

    class FakeAccountRepository:
        def __init__(self, _session):
            pass

        async def update_unrealized_pnl(self, _model_name, _unrealized_pnl):
            pass

    class FakeLiveOkx:
        async def get_positions_strict(self):
            return [
                {
                    "symbol": "ETH-USDT-SWAP",
                    "side": "short",
                    "contracts": 2.0,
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

    class FakePaperOkx:
        async def get_positions_strict(self):
            return [
                {
                    "symbol": "ETH-USDT-SWAP",
                    "side": "short",
                    "contracts": 2.0,
                    "info": {
                        "instId": "ETH-USDT-SWAP",
                        "posSide": "short",
                        "pos": "-2",
                        "ctVal": "1",
                        "avgPx": "100",
                        "markPx": "95",
                        "upl": "10",
                    },
                }
            ]

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)
    monkeypatch.setattr(mode_manager, "_state_path", tmp_path / "trading-control-state.json")
    monkeypatch.setattr(mode_manager, "_last_state_mtime", 0.0)
    monkeypatch.setattr(mode_manager, "_last_state_size", -1)
    await mode_manager.switch_to_live("ensemble_trader")

    service = OkxSyncService(
        active_okx_provider=lambda: FakeLiveOkx(),
        paper_okx_provider=lambda: FakePaperOkx(),
        symbol_normalizer=normalize_trading_symbol,
        position_profit_peak_recorder=lambda **_kwargs: None,
        position_age_minutes_provider=lambda _created_at: 12.5,
        position_profit_peak_pruner=lambda _open_context: None,
    )

    await service.refresh_position_prices({"ETH/USDT": SimpleNamespace(current_price=80.0)})

    assert updated_prices == [
        (21, pytest.approx(90.0), pytest.approx(20.0)),
        (22, pytest.approx(95.0), pytest.approx(10.0)),
    ]


@pytest.mark.asyncio
async def test_sync_service_treats_open_order_lookup_failure_as_unknown():
    token = "abcdefghi" + "jklmnopqrst" + "uvwxyz123456"
    hidden_value = "plain-credential-value"
    error_text = f"Authorization: Bearer {token} failed password={hidden_value}"
    calls: list[str] = []

    class FakeExecutor:
        async def get_open_orders_strict(self, symbol):
            calls.append(symbol)
            raise RuntimeError(error_text)

    async def okx_executor(mode):
        assert mode == "paper"
        return FakeExecutor()

    service = OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        okx_executor_provider=okx_executor,
    )
    position = SimpleNamespace(
        id=1,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="BTC/USDT",
        side="long",
    )

    result = await service.active_exchange_order_for_local_position(position)

    assert calls == ["BTC/USDT"]
    assert result is not None
    assert result["kind"] == OPEN_ORDER_SNAPSHOT_UNKNOWN_KIND
    assert result["state"] == "unavailable"
    rendered = str(result)
    assert token not in rendered
    assert hidden_value not in rendered
    assert "Authorization: ***" in result["error"]
    assert "password=***" in result["error"]


@pytest.mark.asyncio
async def test_sync_service_open_order_lookup_fails_fast_without_boundaries():
    service = OkxSyncService()
    position = SimpleNamespace(
        id=1,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="BTC/USDT",
        side="long",
    )

    with pytest.raises(RuntimeError, match="symbol_normalizer"):
        await service.active_exchange_order_for_local_position(position)


@pytest.mark.asyncio
async def test_sync_service_exit_position_lookup_failure_returns_unknown(
    monkeypatch: pytest.MonkeyPatch,
):
    token = "abcdefghi" + "jklmnopqrst" + "uvwxyz123456"
    hidden_value = "plain-credential-value"
    error_text = f"Authorization: Bearer {token} failed password={hidden_value}"
    warnings: list[dict[str, Any]] = []

    class FakeLogger:
        def warning(self, _message, **kwargs):
            warnings.append(kwargs)

    class FakeExecutor:
        async def get_positions_strict(self, symbol):
            assert symbol == "BTC/USDT"
            raise RuntimeError(error_text)

    def model_execution_mode(model_name):
        assert model_name == "ensemble_trader"
        return "paper"

    async def okx_executor(mode):
        assert mode == "paper"
        return FakeExecutor()

    def parse_float(value, default=0.0):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    monkeypatch.setattr(sync_module, "logger", FakeLogger())

    result = await OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        model_execution_mode_provider=model_execution_mode,
        okx_executor_provider=okx_executor,
        float_parser=parse_float,
    ).has_matching_exchange_exit_position(
        "ensemble_trader",
        _decision(Action.CLOSE_LONG),
    )

    assert result is None
    rendered = str(warnings)
    assert token not in rendered
    assert hidden_value not in rendered
    assert "Authorization: ***" in rendered
    assert "password=***" in rendered


@pytest.mark.asyncio
async def test_sync_service_exit_position_lookup_uses_okx_inst_id_when_symbol_is_missing():
    class FakeExecutor:
        async def get_positions_strict(self, symbol):
            assert symbol == "SPK/USDT"
            return [
                {
                    "symbol": "",
                    "side": "",
                    "contracts": None,
                    "info": {
                        "instId": "SPK-USDT-SWAP",
                        "posSide": "long",
                        "pos": "18",
                        "ctVal": "1",
                        "avgPx": "0.012",
                        "markPx": "0.013",
                    },
                }
            ]

    def parse_float(value, default=0.0):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    async def okx_executor(mode):
        assert mode == "paper"
        return FakeExecutor()

    decision = DecisionOutput(
        model_name="ensemble_trader",
        symbol="SPK/USDT",
        action=Action.CLOSE_LONG,
        confidence=0.8,
        reasoning="close spk",
        position_size_pct=1.0,
        suggested_leverage=3.0,
        raw_response={},
        feature_snapshot={"current_price": 0.013},
    )

    result = await OkxSyncService(
        symbol_normalizer=normalize_trading_symbol,
        model_execution_mode_provider=lambda _model_name: "paper",
        okx_executor_provider=okx_executor,
        float_parser=parse_float,
    ).has_matching_exchange_exit_position("ensemble_trader", decision)

    assert result is True


@pytest.mark.asyncio
async def test_sync_service_exit_position_lookup_fails_fast_without_boundaries():
    service = OkxSyncService()

    with pytest.raises(RuntimeError, match="symbol_normalizer"):
        await service.has_matching_exchange_exit_position(
            "ensemble_trader",
            _decision(Action.CLOSE_LONG),
        )


@pytest.mark.asyncio
async def test_open_positions_context_returns_empty_when_okx_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    token = "abcdefghi" + "jklmnopqrst" + "uvwxyz123456"
    hidden_value = "plain-credential-value"
    error_text = f"Authorization: Bearer {token} failed password={hidden_value}"
    warnings: list[dict[str, Any]] = []

    class FakeLogger:
        def warning(self, _message, **kwargs):
            warnings.append(kwargs)

    class FakeOKX:
        async def get_positions_strict(self):
            raise RuntimeError(error_text)

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_position_records(self, **_kwargs):
            return [
                SimpleNamespace(
                    model_name="ensemble_trader",
                    symbol="BTC/USDT",
                    side="long",
                    entry_price=100.0,
                    current_price=101.0,
                    quantity=0.2,
                    leverage=3.0,
                    unrealized_pnl=0.2,
                    stop_loss_price=95.0,
                    take_profit_price=110.0,
                    is_open=True,
                    created_at=None,
                )
            ]

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    def parse_float(value, default=0.0):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)
    monkeypatch.setattr(sync_module, "logger", FakeLogger())

    result = await OkxSyncService(
        symbol_normalizer=lambda symbol: symbol,
        float_parser=parse_float,
        active_okx_provider=lambda: FakeOKX(),
        exchange_position_open_checker=lambda position: bool(position),
    ).get_open_positions_context()

    assert result == []
    rendered = str(warnings)
    assert token not in rendered
    assert hidden_value not in rendered
    assert "Authorization: ***" in rendered
    assert "password=***" in rendered


@pytest.mark.asyncio
async def test_open_positions_context_matches_okx_net_mode_position(
    monkeypatch: pytest.MonkeyPatch,
):
    class FakeOKX:
        async def get_positions_strict(self):
            return [
                {
                    "contractSize": 1.0,
                    "info": {
                        "instId": "SPK-USDT-SWAP",
                        "posSide": "net",
                        "pos": "-200",
                        "ctVal": "1",
                        "avgPx": "0.01785",
                        "markPx": "0.0177",
                        "upl": "0.03",
                    },
                }
            ]

    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_position_records(self, **_kwargs):
            return [
                SimpleNamespace(
                    model_name="ensemble_trader",
                    symbol="SPK/USDT",
                    side="short",
                    entry_price=0.0179,
                    current_price=0.01769,
                    quantity=100.0,
                    leverage=2.0,
                    unrealized_pnl=0.021,
                    stop_loss_price=None,
                    take_profit_price=None,
                    is_open=True,
                    created_at=None,
                    okx_inst_id="SPK-USDT-SWAP",
                    okx_pos_id="3688338318498172929",
                )
            ]

    @asynccontextmanager
    async def fake_session_ctx():
        yield object()

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=normalize_trading_symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
        paper_positions_provider=lambda: [],
        active_okx_provider=lambda: FakeOKX(),
        exchange_position_open_checker=lambda position: bool(
            (position.get("info") or {}).get("pos")
        ),
    ).get_open_positions_context()

    assert len(result) == 1
    assert result[0]["symbol"] == "SPK/USDT"
    assert result[0]["side"] == "short"
    assert result[0]["quantity"] == pytest.approx(200.0)
    assert result[0]["entry_price"] == pytest.approx(0.01785)
    assert result[0]["current_price"] == pytest.approx(0.0177)
    assert result[0]["unrealized_pnl"] == pytest.approx(0.03)


@pytest.mark.asyncio
async def test_open_positions_context_fails_fast_without_boundaries():
    service = OkxSyncService()

    with pytest.raises(RuntimeError, match="symbol_normalizer"):
        await service.get_open_positions_context()


@pytest.mark.asyncio
async def test_local_open_positions_context_returns_db_positions_without_okx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTradeRepository:
        def __init__(self, _session):
            pass

        async def get_position_records(self, **_kwargs):
            return [
                SimpleNamespace(
                    model_name="ensemble_trader",
                    symbol="BTC/USDT",
                    side="long",
                    entry_price=100.0,
                    current_price=101.5,
                    quantity=0.25,
                    leverage=2.0,
                    unrealized_pnl=0.375,
                    stop_loss_price=95.0,
                    take_profit_price=110.0,
                    is_open=True,
                    created_at=None,
                    okx_inst_id="BTC-USDT-SWAP",
                    okx_pos_id="pos-1",
                    entry_exchange_order_id="entry-1",
                )
            ]

    class FakeScalarResult:
        def scalars(self):
            return self

        def all(self):
            return []

    execute_calls: list[str] = []

    class FakeSession:
        async def execute(self, _statement):
            execute_calls.append("execute")
            return FakeScalarResult()

    @asynccontextmanager
    async def fake_session_ctx():
        yield FakeSession()

    monkeypatch.setattr(sync_module, "TradeRepository", FakeTradeRepository)
    monkeypatch.setattr(sync_module, "get_read_session_ctx", fake_session_ctx)

    result = await OkxSyncService(
        symbol_normalizer=normalize_trading_symbol,
        float_parser=lambda value, default=0.0: default if value is None else float(value),
    ).get_local_open_positions_context(
        strict=True,
    )

    assert len(result) == 1
    position = result[0]
    assert position["model_name"] == "ensemble_trader"
    assert position["symbol"] == "BTC/USDT"
    assert position["side"] == "long"
    assert position["entry_price"] == pytest.approx(100.0)
    assert position["current_price"] == pytest.approx(101.5)
    assert position["quantity"] == pytest.approx(0.25)
    assert position["leverage"] == pytest.approx(2.0)
    assert position["unrealized_pnl"] == pytest.approx(0.375)
    assert position["stop_loss"] == pytest.approx(95.0)
    assert position["take_profit"] == pytest.approx(110.0)
    assert position["okx_inst_id"] == "BTC-USDT-SWAP"
    assert position["okx_pos_id"] == "pos-1"
    assert position["entry_exchange_order_id"] == "entry-1"
    assert execute_calls == ["execute"]


@pytest.mark.asyncio
async def test_market_round_reuses_short_lived_open_positions_context_cache() -> None:
    service = TradingService.__new__(TradingService)
    service._open_positions_context_cache = {}
    service._open_positions_context_refresh_task = None
    calls = 0

    async def load_positions():
        nonlocal calls
        calls += 1
        return [{"symbol": "BTC/USDT", "side": "long", "is_open": True}]

    service._get_open_positions_context = load_positions  # type: ignore[method-assign]

    first = await service._open_positions_context_for_round("market")
    second = await service._open_positions_context_for_round("market")

    assert first == second == [{"symbol": "BTC/USDT", "side": "long", "is_open": True}]
    assert calls == 1
    task = service._open_positions_context_refresh_task
    if task is not None and not task.done():
        await task


@pytest.mark.asyncio
async def test_position_round_refreshes_open_positions_context_authoritatively() -> None:
    service = TradingService.__new__(TradingService)
    service._open_positions_context_cache = {
        "created_at": datetime.now(UTC),
        "positions": [{"symbol": "OLD/USDT", "side": "long", "is_open": True}],
    }
    service._open_positions_context_refresh_task = None
    calls = 0

    async def load_positions():
        nonlocal calls
        calls += 1
        return [{"symbol": "ETH/USDT", "side": "short", "is_open": True}]

    service._get_open_positions_context = load_positions  # type: ignore[method-assign]
    service._okx_authoritative_sync_context_is_usable_for_market_scan = lambda: False  # type: ignore[method-assign]

    result = await service._open_positions_context_for_round("position")

    assert result == [{"symbol": "ETH/USDT", "side": "short", "is_open": True}]
    assert calls == 1
    assert service._open_positions_context_cache["positions"] == result


@pytest.mark.asyncio
async def test_position_round_uses_local_context_after_fresh_authoritative_sync() -> None:
    service = TradingService.__new__(TradingService)
    service._open_positions_context_cache = {}
    authoritative_calls = 0
    local_calls = 0

    async def load_authoritative():
        nonlocal authoritative_calls
        authoritative_calls += 1
        return [{"symbol": "OLD/USDT", "side": "long", "is_open": True}]

    async def load_local(*, strict: bool = False):
        nonlocal local_calls
        assert strict is True
        local_calls += 1
        return [{"symbol": "ETH/USDT", "side": "short", "is_open": True}]

    service._get_open_positions_context = load_authoritative  # type: ignore[method-assign]
    service._get_local_open_positions_context = load_local  # type: ignore[method-assign]
    service._okx_authoritative_sync_context_is_usable_for_market_scan = lambda: True  # type: ignore[method-assign]

    result = await service._open_positions_context_for_round("position")

    assert result == [{"symbol": "ETH/USDT", "side": "short", "is_open": True}]
    assert local_calls == 1
    assert authoritative_calls == 0


@pytest.mark.asyncio
async def test_market_round_uses_local_positions_after_fresh_okx_sync() -> None:
    service = TradingService.__new__(TradingService)
    service._open_positions_context_cache = {}
    service._open_positions_context_refresh_task = None
    service.okx_authoritative_sync_interval_seconds = lambda: 20.0  # type: ignore[method-assign]
    service._okx_authoritative_sync_task = None
    service._okx_authoritative_sync_last_success_at = datetime.now(UTC)
    service._okx_authoritative_sync_last_failure_at = None
    service._okx_authoritative_sync_last_error = None
    service._okx_authoritative_sync_last_requires_attention_count = 0
    service._okx_authoritative_sync_last_degraded_count = 0
    service._okx_authoritative_sync_last_samples = []
    authoritative_calls = 0
    local_calls = 0

    async def load_authoritative():
        nonlocal authoritative_calls
        authoritative_calls += 1
        return [{"symbol": "AUTH/USDT", "side": "long", "is_open": True}]

    async def load_local(
        *,
        strict: bool = False,
    ):
        nonlocal local_calls
        assert strict is True
        local_calls += 1
        return [{"symbol": "LOCAL/USDT", "side": "short", "is_open": True}]

    service._get_open_positions_context = load_authoritative  # type: ignore[method-assign]
    service._get_local_open_positions_context = load_local  # type: ignore[method-assign]

    result = await service._open_positions_context_for_round("market")

    assert result == [{"symbol": "LOCAL/USDT", "side": "short", "is_open": True}]
    assert local_calls == 1
    assert authoritative_calls == 0
    task = service._open_positions_context_refresh_task
    if task is not None and not task.done():
        await task
    assert authoritative_calls == 1


@pytest.mark.asyncio
async def test_market_round_falls_back_to_authoritative_when_local_positions_fail() -> None:
    service = TradingService.__new__(TradingService)
    service._open_positions_context_cache = {}
    service._open_positions_context_refresh_task = None
    service.okx_authoritative_sync_interval_seconds = lambda: 20.0  # type: ignore[method-assign]
    service._okx_authoritative_sync_task = None
    service._okx_authoritative_sync_last_success_at = datetime.now(UTC)
    service._okx_authoritative_sync_last_failure_at = None
    service._okx_authoritative_sync_last_error = None
    service._okx_authoritative_sync_last_requires_attention_count = 0
    service._okx_authoritative_sync_last_degraded_count = 0
    service._okx_authoritative_sync_last_samples = []
    authoritative_calls = 0

    async def load_authoritative():
        nonlocal authoritative_calls
        authoritative_calls += 1
        return [{"symbol": "AUTH/USDT", "side": "long", "is_open": True}]

    async def load_local(*, strict: bool = False, include_profit_first_metadata: bool = True):
        assert strict is True
        assert include_profit_first_metadata is False
        raise RuntimeError("db unavailable")

    service._get_open_positions_context = load_authoritative  # type: ignore[method-assign]
    service._get_local_open_positions_context = load_local  # type: ignore[method-assign]

    result = await service._open_positions_context_for_round("market")

    assert result == [{"symbol": "AUTH/USDT", "side": "long", "is_open": True}]
    assert authoritative_calls == 1


@pytest.mark.asyncio
async def test_market_strategy_context_account_equity_uses_cached_balance() -> None:
    service = TradingService.__new__(TradingService)
    service._okx_balance_snapshot_cache = {
        "paper": {
            "snapshot": {"free": 234.5, "equity": 250.0, "allocatable": 250.0},
            "fetched_at": datetime.now(UTC) - timedelta(seconds=30),
        }
    }
    service._okx_balance_snapshot_refresh_tasks = {}
    allocated_calls = 0
    refresh_calls: list[str] = []

    async def allocated(_mode: str):
        nonlocal allocated_calls
        allocated_calls += 1
        return 0.0

    service.allocated_order_balance = allocated  # type: ignore[method-assign]
    service._schedule_okx_balance_snapshot_refresh = refresh_calls.append  # type: ignore[method-assign]
    token = trading_service._analysis_scope_context.set("market")
    try:
        result = await service._strategy_context_account_equity("paper")
    finally:
        trading_service._analysis_scope_context.reset(token)

    assert result == 234.5
    assert allocated_calls == 0
    assert refresh_calls == []


@pytest.mark.asyncio
async def test_pre_order_facts_reuse_recent_balance_after_temporary_okx_error() -> None:
    service = TradingService.__new__(TradingService)
    service._okx_balance_snapshot_cache = {
        "paper": {
            "snapshot": {
                "free": 234.5,
                "equity": 250.0,
                "allocatable": 234.5,
            },
            "fetched_at": datetime.now(UTC) - timedelta(seconds=30),
        }
    }
    service._okx_authoritative_sync_status_payload = lambda: {
        "status": "warning",
        "fresh_success_available": False,
    }

    class TemporaryBalanceExecutor:
        async def pre_order_execution_facts(self, _symbol: str, _side: str) -> dict[str, Any]:
            return {
                "production_eligible": False,
                "reason": (
                    "okx_pre_order_account_equity_missing,"
                    "okx_pre_order_available_margin_missing"
                ),
                "balance_snapshot": {
                    "error": "OKX API error [50004]: private request timeout"
                },
                "inst_id": "BTC-USDT-SWAP",
                "feature_snapshot": {"current_price": 100.0},
                "policy_provenance": {"source": "okx_native"},
            }

    async def get_executor(_mode: str) -> TemporaryBalanceExecutor:
        return TemporaryBalanceExecutor()

    service._get_okx_executor_for_mode = get_executor  # type: ignore[method-assign]
    decision = _decision(Action.LONG)
    decision.symbol = "BTC/USDT"

    result = await service.pre_order_execution_facts("paper", decision)

    assert result["production_eligible"] is True
    assert result["account_equity_usdt"] == pytest.approx(250.0)
    assert result["available_margin_usdt"] == pytest.approx(234.5)
    assert result["balance_source"] == "cached_okx_balance_snapshot"
    assert result["requires_final_balance_recheck"] is True
    assert result["policy_provenance"]["balance_source"] == "cached_okx_balance_snapshot"


@pytest.mark.asyncio
async def test_pre_order_51001_is_written_to_candidate_negative_cache() -> None:
    service = TradingService.__new__(TradingService)
    service._entry_unavailable_cache_persist_enabled = False
    service._unavailable_entry_symbols_by_mode = {"paper": {}, "live": {}}

    class UnavailableInstrumentExecutor:
        async def pre_order_execution_facts(self, _symbol: str, _side: str) -> dict[str, Any]:
            return {
                "production_eligible": False,
                "reason": "okx_private_entry_instrument_unavailable",
                "error_code": "51001",
                "symbol": "WAL/USDT",
                "inst_id": "WAL-USDT-SWAP",
                "feature_snapshot": {},
            }

    async def get_executor(_mode: str) -> UnavailableInstrumentExecutor:
        return UnavailableInstrumentExecutor()

    service._get_okx_executor_for_mode = get_executor  # type: ignore[method-assign]
    decision = _decision(Action.SHORT)
    decision.symbol = "WAL/USDT"

    result = await service.pre_order_execution_facts("paper", decision)

    assert result["production_eligible"] is False
    cached = service._unavailable_entry_symbols_by_mode["paper"]["WAL/USDT"]
    assert cached["error_code"] == "51001"
    assert cached["reason"] == "okx_private_entry_instrument_unavailable"
    assert cached["analysis_only"] is True


@pytest.mark.asyncio
async def test_pre_order_environment_incompatibility_is_temporarily_cached() -> None:
    service = TradingService.__new__(TradingService)
    service._entry_unavailable_cache_persist_enabled = False
    service._unavailable_entry_symbols_by_mode = {"paper": {}, "live": {}}

    class IncompatibleEnvironmentExecutor:
        async def pre_order_execution_facts(self, _symbol: str, _side: str) -> dict[str, Any]:
            return {
                "production_eligible": False,
                "reason": "okx_entry_live_execution_environment_incompatible",
                "symbol": "IRYS/USDT",
                "inst_id": "IRYS-USDT-SWAP",
                "feature_snapshot": {},
                "environment_compatibility": {
                    "compatible": False,
                    "blockers": ["environment_price_drift_exceeded"],
                },
            }

    async def get_executor(_mode: str) -> IncompatibleEnvironmentExecutor:
        return IncompatibleEnvironmentExecutor()

    service._get_okx_executor_for_mode = get_executor  # type: ignore[method-assign]
    decision = _decision(Action.LONG)
    decision.symbol = "IRYS/USDT"

    result = await service.pre_order_execution_facts("paper", decision)

    assert result["production_eligible"] is False
    cached = service._unavailable_entry_symbols_by_mode["paper"]["IRYS/USDT"]
    assert cached["reason"] == "okx_entry_live_execution_environment_incompatible"
    assert cached["analysis_only"] is True
    assert cached["execution_verified"] is False


@pytest.mark.asyncio
async def test_pre_order_missing_execution_market_uses_long_negative_cache() -> None:
    service = TradingService.__new__(TradingService)
    service._entry_unavailable_cache_persist_enabled = False
    service._unavailable_entry_symbols_by_mode = {"paper": {}, "live": {}}

    class MissingExecutionMarketExecutor:
        async def pre_order_execution_facts(self, _symbol: str, _side: str) -> dict[str, Any]:
            return {
                "production_eligible": False,
                "reason": "okx_pre_order_execution_market_unavailable",
                "symbol": "CRWV/USDT",
                "inst_id": "CRWV-USDT-SWAP",
                "feature_snapshot": {},
                "environment_compatibility": {
                    "checked": True,
                    "compatible": False,
                    "blockers": ["execution_market_unavailable"],
                },
            }

    async def get_executor(_mode: str) -> MissingExecutionMarketExecutor:
        return MissingExecutionMarketExecutor()

    service._get_okx_executor_for_mode = get_executor  # type: ignore[method-assign]
    decision = _decision(Action.LONG)
    decision.symbol = "CRWV/USDT"

    result = await service.pre_order_execution_facts("paper", decision)

    assert result["production_eligible"] is False
    cached = service._unavailable_entry_symbols_by_mode["paper"]["CRWV/USDT"]
    assert cached["reason"] == "okx_pre_order_execution_market_unavailable"
    assert cached["analysis_only"] is True
    assert cached["execution_verified"] is False
    assert datetime.fromisoformat(cached["expires_at"]) - datetime.now(UTC) > timedelta(
        hours=5, minutes=59
    )


@pytest.mark.asyncio
async def test_pre_order_transient_market_probe_failure_is_not_cached() -> None:
    service = TradingService.__new__(TradingService)
    service._entry_unavailable_cache_persist_enabled = False
    service._unavailable_entry_symbols_by_mode = {"paper": {}, "live": {}}

    class TransientMarketProbeExecutor:
        async def pre_order_execution_facts(self, _symbol: str, _side: str) -> dict[str, Any]:
            return {
                "production_eligible": False,
                "reason": "okx_pre_order_execution_market_unavailable",
                "symbol": "CRWV/USDT",
                "inst_id": "CRWV-USDT-SWAP",
                "feature_snapshot": {},
                "environment_compatibility": {
                    "checked": True,
                    "compatible": False,
                    "blockers": ["execution_market_unavailable", "request_timeout"],
                },
            }

    async def get_executor(_mode: str) -> TransientMarketProbeExecutor:
        return TransientMarketProbeExecutor()

    service._get_okx_executor_for_mode = get_executor  # type: ignore[method-assign]
    decision = _decision(Action.LONG)
    decision.symbol = "CRWV/USDT"

    result = await service.pre_order_execution_facts("paper", decision)

    assert result["production_eligible"] is False
    assert service._unavailable_entry_symbols_by_mode["paper"] == {}


@pytest.mark.asyncio
async def test_pre_order_facts_reuse_recent_balance_after_empty_okx_snapshot() -> None:
    service = TradingService.__new__(TradingService)
    service._okx_balance_snapshot_cache = {
        "paper": {
            "snapshot": {"free": 234.5, "equity": 250.0, "allocatable": 234.5},
            "fetched_at": datetime.now(UTC) - timedelta(seconds=30),
        }
    }
    service._okx_authoritative_sync_status_payload = lambda: {
        "status": "ok",
        "fresh_success_available": True,
    }

    class EmptyBalanceExecutor:
        async def pre_order_execution_facts(self, _symbol: str, _side: str) -> dict[str, Any]:
            return {
                "production_eligible": False,
                "reason": (
                    "okx_pre_order_account_equity_missing,"
                    "okx_pre_order_available_margin_missing"
                ),
                "balance_snapshot": {"equity": 0.0, "free": 0.0},
                "inst_id": "BTC-USDT-SWAP",
                "feature_snapshot": {"current_price": 100.0},
                "policy_provenance": {"source": "okx_native"},
            }

    async def get_executor(_mode: str) -> EmptyBalanceExecutor:
        return EmptyBalanceExecutor()

    service._get_okx_executor_for_mode = get_executor  # type: ignore[method-assign]
    decision = _decision(Action.LONG)
    decision.symbol = "BTC/USDT"

    result = await service.pre_order_execution_facts("paper", decision)

    assert result["production_eligible"] is True
    assert result["balance_source"] == "cached_okx_balance_snapshot"
    assert result["policy_provenance"]["fallback_reason"] == "okx_private_balance_empty_snapshot"


@pytest.mark.asyncio
async def test_market_strategy_context_account_equity_uses_previous_context_without_cache() -> None:
    service = TradingService.__new__(TradingService)
    service._okx_balance_snapshot_cache = {}
    service._current_strategy_mode_context = {"account_equity": 321.0}
    allocated_calls = 0

    async def allocated(_mode: str):
        nonlocal allocated_calls
        allocated_calls += 1
        return 0.0

    service.allocated_order_balance = allocated  # type: ignore[method-assign]
    token = trading_service._analysis_scope_context.set("market")
    try:
        result = await service._strategy_context_account_equity("paper")
    finally:
        trading_service._analysis_scope_context.reset(token)

    assert result == 321.0
    assert allocated_calls == 0
    assert service._last_strategy_context_account_equity_source == "previous_strategy_context"


@pytest.mark.asyncio
async def test_position_review_service_runs_sl_tp_and_executes_review_candidates():
    decision = _decision(Action.CLOSE_LONG)
    assessment = SimpleNamespace(warnings=[])
    claimed: list[str] = []
    round_ids: set[int] = set()
    executions: list[tuple[Any, ...]] = []
    stages: list[str] = []

    def set_loop_stage(stage):
        stages.append(stage)

    async def enforce_sl_tp(feature_vectors):
        return [
            {
                "model_name": "ensemble_trader",
                "symbol": "ETH/USDT",
                "trigger": "take_profit",
                "quantity": 1.2,
                "exit_price": 2000.0,
                "status": "filled",
            }
        ]

    async def open_positions_context():
        return [{"model_name": "ensemble_trader", "symbol": "BTC/USDT", "side": "long"}]

    async def review_open_positions(
        open_positions,
        feature_vectors,
        *,
        results,
        round_decision_ids,
        position_entry_pause_reason,
        max_groups_override,
    ):
        assert max_groups_override == 3
        return [("BTC/USDT", "ensemble_trader", decision, assessment, 456)], set()

    async def claim_symbol(symbol, owner):
        assert owner == "position"
        return True

    async def execute_candidate(
        symbol,
        model_name,
        decision_arg,
        assessment_arg,
        decision_db_id,
        results,
        *,
        open_positions=None,
    ):
        executions.append(
            (symbol, model_name, decision_arg.action.value, decision_db_id, open_positions)
        )

    async def record_stage(*args, **kwargs):
        return {}

    async def mark_reason(decision_id, reason):
        return None

    service = PositionReviewService(
        loop_stage_setter=set_loop_stage,
        sl_tp_enforcer=enforce_sl_tp,
        open_positions_context_provider=open_positions_context,
        position_reviewer=review_open_positions,
        analysis_symbol_claimer=claim_symbol,
        symbol_normalizer=lambda symbol: symbol,
        candidate_executor=execute_candidate,
        decision_stage_recorder=record_stage,
        decision_reason_marker=mark_reason,
    )
    results: dict[str, Any] = {"executions": []}
    open_positions, blocked = await service.review_open_positions(
        feature_vectors={"BTC/USDT": object()},
        results=results,
        round_decision_ids=round_ids,
        open_positions=[],
        position_entry_pause_reason=None,
        max_groups_override=3,
        claimed_analysis_symbols=claimed,
    )

    assert stages == ["enforce_sl_tp", "review_open_positions"]
    assert results["executions"][0]["action"] == "auto_close_take_profit"
    assert open_positions == [
        {"model_name": "ensemble_trader", "symbol": "BTC/USDT", "side": "long"}
    ]
    assert blocked == {("ensemble_trader", "BTC/USDT")}
    assert claimed == ["BTC/USDT"]
    assert round_ids == {456}
    assert executions == [("BTC/USDT", "ensemble_trader", "close_long", 456, open_positions)]


@pytest.mark.asyncio
async def test_position_review_service_records_claim_skip_for_review_candidates():
    decision = _decision(Action.LONG)
    assessment = SimpleNamespace(warnings=[])
    stages: list[tuple[Any, ...]] = []
    reasons: list[tuple[int, str]] = []

    async def enforce_sl_tp(_feature_vectors):
        return []

    async def open_positions_context():
        return [{"model_name": "ensemble_trader", "symbol": "BTC/USDT", "side": "long"}]

    async def review_open_positions(
        open_positions,
        feature_vectors,
        *,
        results,
        round_decision_ids,
        position_entry_pause_reason,
        max_groups_override,
    ):
        return [("BTC/USDT", "ensemble_trader", decision, assessment, 789)], set()

    async def claim_symbol(_symbol, _owner):
        return False

    async def execute_candidate(*_args, **_kwargs):
        raise AssertionError("claim-failed position candidate must not execute")

    async def record_stage(
        decision_id,
        decision_arg,
        stage,
        status,
        reason,
        data=None,
        **_kwargs,
    ):
        stages.append((decision_id, decision_arg, stage, status, reason, data))
        return {}

    async def mark_reason(decision_id, reason):
        reasons.append((decision_id, reason))

    service = PositionReviewService(
        loop_stage_setter=lambda _stage: None,
        sl_tp_enforcer=enforce_sl_tp,
        open_positions_context_provider=open_positions_context,
        position_reviewer=review_open_positions,
        analysis_symbol_claimer=claim_symbol,
        symbol_normalizer=lambda symbol: symbol,
        candidate_executor=execute_candidate,
        decision_stage_recorder=record_stage,
        decision_reason_marker=mark_reason,
    )
    results: dict[str, Any] = {"executions": [], "decisions": []}

    _open_positions, blocked = await service.review_open_positions(
        feature_vectors={"BTC/USDT": object()},
        results=results,
        round_decision_ids=set(),
        open_positions=[],
        position_entry_pause_reason=None,
        max_groups_override=3,
        claimed_analysis_symbols=[],
    )

    assert blocked == set()
    assert stages[0][0] == 789
    assert stages[0][2] == DecisionStage.STRATEGY_ARBITRATION
    assert stages[0][3] == DecisionStageStatus.SKIPPED
    assert stages[0][5]["skip_kind"] == "position_analysis_symbol_claimed"
    assert reasons == [(789, stages[0][4])]
    assert results["decisions"][0]["execution_status"] == "skipped"
    assert "另一条分析流程" in results["decisions"][0]["reason"]


@pytest.mark.asyncio
async def test_position_review_reuses_round_positions_when_fast_sl_tp_has_no_action():
    decision = _decision(Action.CLOSE_LONG)
    assessment = SimpleNamespace(warnings=[])
    calls: list[tuple[Any, ...]] = []
    initial_positions = [{"model_name": "ensemble_trader", "symbol": "BTC/USDT", "side": "long"}]

    async def enforce_sl_tp(feature_vectors, *, open_positions=None):
        calls.append(("sl_tp_positions", open_positions is initial_positions))
        return []

    async def open_positions_context():
        calls.append(("open_positions_refresh",))
        return [{"model_name": "ensemble_trader", "symbol": "ETH/USDT", "side": "short"}]

    async def review_open_positions(
        open_positions,
        feature_vectors,
        *,
        results,
        round_decision_ids,
        position_entry_pause_reason,
        max_groups_override,
    ):
        calls.append(("review_positions", open_positions is initial_positions))
        return [("BTC/USDT", "ensemble_trader", decision, assessment, 777)], set()

    async def claim_symbol(_symbol, _owner):
        return False

    async def record_stage(*args, **kwargs):
        return {}

    async def mark_reason(*args, **kwargs):
        return None

    service = PositionReviewService(
        loop_stage_setter=lambda _stage: None,
        sl_tp_enforcer=enforce_sl_tp,
        open_positions_context_provider=open_positions_context,
        position_reviewer=review_open_positions,
        analysis_symbol_claimer=claim_symbol,
        symbol_normalizer=lambda symbol: symbol,
        candidate_executor=lambda *args, **kwargs: asyncio.sleep(0),
        decision_stage_recorder=record_stage,
        decision_reason_marker=mark_reason,
    )
    results: dict[str, Any] = {"executions": [], "decisions": []}

    open_positions, _blocked = await service.review_open_positions(
        feature_vectors={"BTC/USDT": object()},
        results=results,
        round_decision_ids=set(),
        open_positions=initial_positions,
        position_entry_pause_reason=None,
        max_groups_override=1,
        claimed_analysis_symbols=[],
    )

    assert open_positions is initial_positions
    assert calls == [
        ("sl_tp_positions", True),
        ("review_positions", True),
    ]
    assert results["position_review_diagnostics"][0]["kind"] == "reused_round_open_positions"


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh_fails", [False, True])
async def test_position_review_refreshes_after_protection_timeout(refresh_fails):
    initial = [{"symbol": "BTC/USDT", "quantity": 3.0}]
    remaining = [{"symbol": "BTC/USDT", "quantity": 1.0}]
    calls = []

    async def enforce_sl_tp(_feature_vectors):
        calls.append("protection")
        raise TimeoutError

    async def refresh(*, force_refresh=False):
        calls.append(("refresh", force_refresh))
        if refresh_fails:
            raise RuntimeError("position snapshot unavailable")
        return remaining

    async def review(positions, _features, **_kwargs):
        calls.append("review")
        assert positions is remaining
        return [], set()

    service = PositionReviewService(
        loop_stage_setter=lambda _stage: None,
        sl_tp_enforcer=enforce_sl_tp,
        open_positions_context_provider=refresh,
        position_reviewer=review,
        analysis_symbol_claimer=lambda *_args: asyncio.sleep(0),
        symbol_normalizer=lambda symbol: symbol,
        candidate_executor=lambda *_args: asyncio.sleep(0),
        decision_stage_recorder=lambda *_args: asyncio.sleep(0),
        decision_reason_marker=lambda *_args: asyncio.sleep(0),
    )
    results: dict[str, Any] = {"executions": []}
    positions, handled = await service.review_open_positions(
        feature_vectors={},
        results=results,
        round_decision_ids=set(),
        open_positions=initial,
        position_entry_pause_reason=None,
        max_groups_override=1,
        claimed_analysis_symbols=[],
    )

    assert handled == set()
    assert results["position_review_diagnostics"][0]["kind"] == "position_review_stage_timeout"
    if refresh_fails:
        assert calls == ["protection", ("refresh", True)]
        assert positions is initial
        assert results["position_review_diagnostics"][1]["kind"] == "position_review_stage_error"
    else:
        assert calls == ["protection", ("refresh", True), "review"]
        assert positions is remaining


@pytest.mark.asyncio
async def test_execute_position_review_candidate_waits_for_handoff_after_outer_timeout():
    service = TradingService.__new__(TradingService)
    calls: list[tuple[Any, ...]] = []
    decision = _decision(Action.LONG)
    assessment = SimpleNamespace(warnings=[])

    async def mark_reason(decision_id, reason):
        calls.append(("reason", decision_id, reason))

    async def execute_candidate(
        symbol,
        model_name,
        decision_arg,
        assessment_arg,
        decision_db_id,
        results,
        *,
        open_positions=None,
    ):
        calls.append(("execute_start", symbol, model_name, decision_arg.action.value))
        await asyncio.sleep(0.03)
        calls.append(("execute_done", symbol, model_name, decision_arg.action.value))
        return ExecutionResult(
            order_id="local-1",
            symbol=symbol,
            side=decision_arg.action.value,
            order_type="market",
            quantity=1.0,
            price=100.0,
            status=OrderStatus.FILLED,
            exchange_order_id="okx-1",
        )

    async def ensure_final(decision_id, symbol, model_name, decision_arg, results):
        calls.append(("ensure", decision_id, symbol, model_name, decision_arg.action.value))

    service._mark_decision_reason = mark_reason  # type: ignore[method-assign]
    service._execute_candidate = execute_candidate  # type: ignore[method-assign]
    service.decision_final_state_ensurer = SimpleNamespace(ensure=ensure_final)

    result = await asyncio.wait_for(
        service.execute_position_review_candidate(
            "BTC/USDT",
            "ensemble_trader",
            decision,
            assessment,
            901,
            {"executions": []},
            open_positions=[{"symbol": "BTC/USDT"}],
        ),
        timeout=0.01,
    )

    assert result is not None
    assert result.exchange_order_id == "okx-1"
    assert ("execute_start", "BTC/USDT", "ensemble_trader", "long") in calls
    assert ("execute_done", "BTC/USDT", "ensemble_trader", "long") in calls
    assert ("ensure", 901, "BTC/USDT", "ensemble_trader", "long") in calls


@pytest.mark.asyncio
async def test_position_review_post_decision_handoff_finishes_after_stage_timeout():
    service = TradingService.__new__(TradingService)
    calls: list[tuple[Any, ...]] = []
    decision = _decision(Action.LONG)
    candidate = ("BTC/USDT", "ensemble_trader", decision, SimpleNamespace(warnings=[]), 902)

    async def record_stage(
        decision_id,
        decision_arg,
        stage,
        status,
        reason,
        data,
    ):
        calls.append(("stage", decision_id, decision_arg.action.value, stage, status, reason, data))
        return {}

    async def slow_post_process():
        calls.append(("post_start", decision.action.value))
        await asyncio.sleep(0.03)
        calls.append(("post_done", decision.action.value))
        return SimpleNamespace(handled=False, candidate=candidate)

    service._record_and_persist_decision_stage = record_stage  # type: ignore[method-assign]

    result = await asyncio.wait_for(
        service._await_position_review_post_decision_handoff(
            slow_post_process(),
            symbol="BTC/USDT",
            model_name="ensemble_trader",
            decision=decision,
            decision_db_id=902,
        ),
        timeout=0.01,
    )

    assert result.handled is False
    assert result.candidate == candidate
    assert ("post_start", "long") in calls
    assert ("post_done", "long") in calls
    stage_calls = [call for call in calls if call[0] == "stage"]
    assert stage_calls
    assert stage_calls[0][3] == DecisionStage.RISK_CHECK
    assert stage_calls[0][4] == DecisionStageStatus.PENDING
    assert stage_calls[0][6]["source"] == "position_review_post_decision_handoff"


@pytest.mark.asyncio
async def test_position_review_post_decision_handoff_stops_at_hard_deadline(monkeypatch):
    service = TradingService.__new__(TradingService)
    calls: list[tuple[Any, ...]] = []
    decision = _decision(Action.LONG)

    async def timeout_handoff(awaitable, **kwargs):
        awaitable.close()
        assert kwargs["timeout_seconds"] == 90.0
        raise trading_service.HandoffTimeoutError(timeout_seconds=90.0)

    async def record_stage(
        decision_id,
        decision_arg,
        stage,
        status,
        reason,
        data,
    ):
        calls.append(("stage", decision_id, stage, status, reason, data))
        return {}

    async def mark_reason(decision_id, reason):
        calls.append(("reason", decision_id, reason))

    monkeypatch.setattr(trading_service, "await_entry_execution_handoff", timeout_handoff)
    service._record_and_persist_decision_stage = record_stage  # type: ignore[method-assign]
    service._mark_decision_reason = mark_reason  # type: ignore[method-assign]

    async def unused():
        return None

    result = await service._await_position_review_post_decision_handoff(
        unused(),
        symbol="BTC/USDT",
        model_name="ensemble_trader",
        decision=decision,
        decision_db_id=903,
    )

    assert result.handled is True
    assert result.candidate is None
    stage_call = next(call for call in calls if call[0] == "stage")
    assert stage_call[2] == DecisionStage.RISK_CHECK
    assert stage_call[3] == DecisionStageStatus.UNKNOWN
    assert stage_call[5]["result_status"] == "unknown"


@pytest.mark.asyncio
async def test_position_review_service_times_out_slow_review_without_stalling_round():
    stages: list[str] = []

    def set_loop_stage(stage):
        stages.append(stage)

    async def enforce_sl_tp(feature_vectors):
        return []

    async def open_positions_context():
        return [{"model_name": "ensemble_trader", "symbol": "BTC/USDT", "side": "long"}]

    async def review_open_positions(
        open_positions,
        feature_vectors,
        *,
        results,
        round_decision_ids,
        position_entry_pause_reason,
        max_groups_override,
    ):
        await asyncio.sleep(10)
        return [], set()

    service = PositionReviewService(
        loop_stage_setter=set_loop_stage,
        sl_tp_enforcer=enforce_sl_tp,
        open_positions_context_provider=open_positions_context,
        position_reviewer=review_open_positions,
        analysis_symbol_claimer=lambda _symbol, _owner: asyncio.sleep(0, result=True),
        symbol_normalizer=lambda symbol: symbol,
        candidate_executor=lambda *args, **kwargs: asyncio.sleep(0),
        decision_stage_recorder=lambda *args, **kwargs: asyncio.sleep(0, result={}),
        decision_reason_marker=lambda *args, **kwargs: asyncio.sleep(0),
        timeout_provider=lambda: 0.01,
    )
    results: dict[str, Any] = {"executions": [], "warnings": []}
    open_positions, blocked = await service.review_open_positions(
        feature_vectors={"BTC/USDT": object()},
        results=results,
        round_decision_ids=set(),
        open_positions=[],
        position_entry_pause_reason=None,
        max_groups_override=3,
        claimed_analysis_symbols=[],
    )

    assert stages == ["enforce_sl_tp", "review_open_positions"]
    assert open_positions == [
        {"model_name": "ensemble_trader", "symbol": "BTC/USDT", "side": "long"}
    ]
    assert blocked == set()
    assert results["position_review_diagnostics"][0]["stage"] == "review_positions"
    assert "持仓复盘阶段超时" in results["warnings"][0]["warning"]


@pytest.mark.asyncio
async def test_position_review_service_fails_fast_without_boundaries():
    service = PositionReviewService()

    with pytest.raises(RuntimeError, match="loop_stage_setter"):
        await service.review_open_positions(
            feature_vectors={},
            results={"executions": []},
            round_decision_ids=set(),
            open_positions=[],
            position_entry_pause_reason=None,
            max_groups_override=1,
            claimed_analysis_symbols=[],
        )


def test_model_training_coordinator_owns_extracted_methods() -> None:
    extracted_methods = {
        "initialize_model_training",
        "start_model_training",
        "stop_model_training",
        "train_local_ai_tools",
        "_maybe_train_local_ai_tools_process",
    }
    assert extracted_methods.isdisjoint(TradingService.__dict__)
    assert (
        extracted_methods
        <= model_training_coordinator.ModelTrainingCoordinatorMixin.__dict__.keys()
    )
