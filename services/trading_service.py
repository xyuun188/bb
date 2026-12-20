"""
Trading service: the central orchestrator.
Wires together data feed, AI brain, risk manager, and executor
into the main trading loop.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import shutil
import sys
from collections import Counter
from collections.abc import Awaitable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import Float, cast, select

from ai_brain.analysis_quality import build_expert_call_contract
from ai_brain.base_model import Action, DecisionOutput
from ai_brain.ensemble_coordinator import EnsembleCoordinator
from ai_brain.model_registry import ModelRegistry
from config.settings import (
    DECISION_MAKER_NAME,
    ENSEMBLE_TRADER_NAME,
    MARKET_ANALYSIS_EXPERT_NAMES,
    settings,
)
from core.feature_availability import availability_timestamp, seal_feature_availability
from core.phase3_model_contract import PHASE3_TARGET_CALLER_TIMEOUT_SECONDS
from core.safe_output import safe_error_tail, safe_error_text
from core.trading_mode import mode_manager
from db.repositories.decision_repo import DecisionRepository
from db.repositories.risk_repo import RiskRepository
from db.repositories.trade_repo import TradeRepository
from db.session import get_read_session_ctx, get_session_ctx
from executor.base_executor import ExecutionResult, OrderStatus
from executor.okx_executor import OKXExecutor
from executor.paper_executor import PaperExecutor
from models.decision import AIDecision
from models.trade import Order, Position
from risk_manager.engine import RiskEngine
from services.account_accounting_service import (
    AccountAccountingService,
    allocatable_balance_from_snapshot,
    balance_from_snapshot,
    tradeable_balance_from_snapshot,
)
from services.analysis_budget import POSITION_REVIEW_MAX_GROUPS_PER_ROUND, AnalysisBudgetPolicy
from services.analysis_services import (
    MarketAnalysisService,
    PositionReviewService,
    round_cancellation_state,
)
from services.authoritative_trade_outcome import (
    load_authoritative_stop_outcomes,
    load_authoritative_trade_outcomes,
)
from services.continuous_model_weight import (
    ContinuousModelWeightEvidenceService,
    ContinuousModelWeightPolicy,
    continuous_model_weight_scenario,
)
from services.daily_performance_service import DailyPerformanceService
from services.daily_side_performance import DailySidePerformanceService
from services.data_service import DataService
from services.decision_final_state_ensurer import DecisionFinalStateEnsurer
from services.decision_freshness import DecisionFreshnessPolicy
from services.decision_persistence_service import DecisionPersistenceService
from services.decision_reason_recovery import DecisionReasonRecoveryPolicy
from services.decision_state import (
    DecisionStage,
    DecisionStageStatus,
    decision_state_from_raw,
    is_decision_terminal_state,
)
from services.dynamic_exit_policy import (
    apply_dynamic_exit,
    evaluate_dynamic_exit_execution_contract,
)
from services.dynamic_position_capacity import DynamicPositionCapacityPolicy
from services.entry_candidate_evidence import EntryCandidateEvidencePolicy
from services.entry_candidate_filter import EntryCandidateFilterPolicy
from services.entry_candidate_queue import EntryCandidateQueuePolicy
from services.entry_capacity import EntryCapacityPolicy
from services.entry_direction_competition import EntryDirectionCompetitionPolicy
from services.entry_execution_handoff import (
    HandoffTimeoutError,
    await_entry_execution_handoff,
)
from services.entry_feature_ranker import EntryFeatureRankerPolicy
from services.entry_fee_provider import EntryFeeProvider
from services.entry_funnel_diagnostics import build_entry_funnel_report
from services.entry_high_risk_review import EntryHighRiskReviewGatePolicy
from services.entry_immediate_execution import EntryImmediateExecutionPlanner
from services.entry_market_data_quality import (
    EntryMarketDataQualityPolicy,
    MarketValueReader,
)
from services.entry_market_prefilter import EntryMarketLLMPrefilterPolicy
from services.entry_market_regime import EntryMarketRegimeContextPolicy, EntryMarketRegimePolicy
from services.entry_opportunity_gate import EntryOpportunityGatePolicy
from services.entry_opportunity_scoring import EntryOpportunityScoringPolicy
from services.entry_position_exposure import EntryPositionExposurePolicy
from services.entry_price_guard import EntryPriceGuardPolicy, entry_environment_reason
from services.entry_priority import EntryExecutionPriorityPolicy
from services.entry_profit_risk_sizing import (
    EntryProfitRiskSizingPolicy,
    build_portfolio_correlation_context,
)
from services.entry_strategy_mode import EntryStrategyModeContextPolicy
from services.entry_suspicious_symbol import EntrySuspiciousSymbolPolicy
from services.entry_symbol_universe import EntrySymbolUniversePolicy
from services.exchange_backed_position_provider import ExchangeBackedPositionProvider
from services.exchange_close_fill_evidence import normalize_external_close_fill_evidence
from services.exchange_close_fill_finder import ExchangeCloseFillFinder
from services.exchange_exit_decision_lineage import (
    apply_exit_decision_lineage,
    load_exit_decision_lineage,
)
from services.exchange_position_state import (
    ExchangePositionStatePolicy,
    ExchangeProtectionMapProvider,
)
from services.execution_allocation_service import ExecutionAllocationService
from services.execution_cost_model import attach_execution_cost_facts
from services.execution_pipelines import EntryExecutionPipeline, ExitExecutionPipeline
from services.execution_result_classifier import ExecutionResultClassifier
from services.execution_result_factory import ExecutionResultFactory
from services.execution_service import ExecutionService
from services.exit_execution_singleflight import ExitExecutionSingleFlightService
from services.exit_position_matcher import ExitPositionMatcher
from services.exit_position_snapshot import ExitPositionSnapshotPolicy
from services.expert_memory_service import ExpertMemoryService
from services.fast_risk_exit_execution import FastRiskExitExecutionProcessor
from services.forced_exit import ForcedExitPolicy
from services.high_risk_review_service import HighRiskReviewService
from services.live_rules_canary_signal import apply_live_rules_canary_signal
from services.local_ai_tools_client import LocalAIToolsClient
from services.manual_trade_execution import ManualTradeExecutionProcessor
from services.manual_trade_risk_assessment import ManualTradeRiskAssessmentPolicy
from services.market_analysis_defer_tracker import MarketAnalysisDeferTracker
from services.market_analysis_selection import MarketAnalysisSelectionPolicy
from services.market_auto_entry_processor import MarketAutoEntryProcessor
from services.market_decision_result_recorder import MarketDecisionResultRecorder
from services.market_decision_risk_assessment import MarketDecisionRiskAssessmentPolicy
from services.market_queued_entry_processor import MarketQueuedEntryProcessor
from services.memory_position_store import MemoryPositionStore
from services.ml_signal_service import (
    MLSignalService,
)
from services.model_contribution_performance import ModelContributionPerformanceService
from services.model_training_coordinator import (
    ModelTrainingCoordinatorMixin,
)
from services.model_training_coordinator import (
    training_process_env as _shared_training_process_env,
)
from services.model_training_state import (
    ModelTrainingStateStore,
)
from services.normal_paper_trade import (
    ensure_normal_paper_trade_contract,
    normal_paper_entry_contract_reasons,
)
from services.okx_balance_snapshot import (
    balance_snapshot_recovery_reason,
    balance_snapshot_verified,
)
from services.okx_entry_environment_compatibility import (
    entry_instrument_definitively_unavailable,
    entry_instrument_unavailable_cache_ttl,
)
from services.okx_error_classifier import (
    is_okx_pair_compliance_restriction,
    is_okx_temporary_service_error,
)
from services.okx_order_fact_sync import (
    OKX_ORDER_FACT_SYNC_RESULT_PREFIX,
    OkxOrderFactSyncService,
)
from services.okx_perpetual_sdk import okx_credential_scope
from services.okx_position_settlement_sync import OkxPositionSettlementSyncService
from services.okx_settlement_fact_sync import OkxSettlementFactSyncService
from services.open_positions_execution_applier import OpenPositionsExecutionApplier
from services.paper_bootstrap_canary import assess_paper_canary_position_horizon
from services.paper_training import assess_paper_training_position_horizon
from services.paper_training_settlements import load_paper_training_profiles
from services.pending_exit_recovery import PendingExitDecisionRecoveryProcessor
from services.portfolio_profit_protection import PortfolioProfitProtectionPolicy
from services.position_execution_persistence import PositionExecutionPersistenceService
from services.position_group_aggregator import PositionGroupAggregator
from services.position_margin import PositionMarginCalculator
from services.position_open_time import position_open_time
from services.position_profit_peak_context import PositionProfitPeakContextPolicy
from services.position_profit_peaks import PositionProfitPeakTracker
from services.position_protection_fallback import PositionProtectionFallbackPolicy
from services.position_protection_rebalance import (
    rebalance_position_protection_after_exit,
)
from services.position_replacement_opportunity import (
    load_position_replacement_opportunity,
)
from services.position_review_batch import PositionReviewBatchPolicy
from services.position_review_decision_processor import (
    PositionReviewDecisionProcessor,
    PositionReviewProcessResult,
)
from services.position_review_decision_service import (
    PositionReviewDecisionRequest,
    PositionReviewDecisionService,
)
from services.position_review_defer_tracker import PositionReviewDeferTracker
from services.position_review_entry_guard import PositionReviewEntryGuardPolicy
from services.position_review_fast_scan_hold import PositionReviewFastScanHoldPolicy
from services.position_review_fast_scan_recorder import PositionReviewFastScanRecorder
from services.position_review_grouping import PositionReviewGroupingPolicy
from services.position_review_outcome import (
    PositionReviewOutcomePolicy,
)
from services.position_review_priority import PositionReviewPriorityPolicy
from services.position_review_result_recorder import PositionReviewResultRecorder
from services.position_review_risk_alert import PositionReviewRiskAlertPolicy
from services.position_review_risk_assessment import PositionReviewRiskAssessmentPolicy
from services.position_settlement import (
    SETTLEMENT_STATUS_SETTLING,
    apply_position_settlement_snapshot,
    build_position_settlement_snapshot,
    funding_fee_from_payload,
    proportional_signed_value,
    settlement_payload_fields,
)
from services.position_snapshot_syncer import PositionSnapshotSyncer
from services.position_time import PositionTimeParser
from services.production_trade_gate import evaluate_production_trade_gate
from services.profit_lock_execution import FAST_PROFIT_LOCK_TRIGGER, fast_profit_lock_eligible
from services.profit_supervision import authoritative_execution_cost_calibration
from services.profit_training_contract import PROFIT_TRAINING_TARGET
from services.same_symbol_reentry import SameSymbolReentryGuard
from services.shadow_backtest_service import (
    SHADOW_SAMPLE_RECOVERY_MAX_BATCH as SHADOW_BACKTEST_MARKET_RECOVERY_LIMIT,
)
from services.shadow_backtest_service import (
    ShadowBacktestService,
)
from services.stale_entry_candidate_expirer import StaleEntryCandidateExpirer
from services.strategy_context_performance import StrategyContextPerformanceService
from services.strategy_learning import StrategyLearningService
from services.symbol_side_performance import SymbolSidePerformanceService
from services.sync_service import OkxSyncService
from services.trade_order_log_service import TradeOrderLogService
from services.trade_recommendation_contract import (
    attach_initial_trade_recommendation,
    attach_risk_adjusted_trade_recommendation,
)
from services.trading_agent_skills import TradingAgentSkillBook
from services.trading_params import DEFAULT_TRADING_PARAMS
from services.trading_policies import EntryPolicy, ExitPolicy, PolicyGateResult
from services.vector_memory import get_vector_memory_service
from web_dashboard.api.text_sanitize import sanitize_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OKX_ORDER_FACT_SYNC_PROCESS_GRACE_SECONDS = 20.0

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class _AnalysisRuntimeState:
    """Runtime status for one independent analysis loop."""

    current_stage: str = "idle"
    last_started_at: datetime | None = None
    last_finished_at: datetime | None = None
    last_error: str | None = None
    current_stage_started_at: datetime | None = None
    recent_stage_durations: list[dict[str, Any]] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return self.last_started_at is not None and (
            self.last_finished_at is None or self.last_finished_at < self.last_started_at
        )


PENDING_FEATURE_CANCEL_DRAIN_SECONDS = 0.25
MARKET_MEMORY_CONTEXT_TIMEOUT_SECONDS = 3.0
MARKET_LOCAL_ML_QUEUE_TIMEOUT_SECONDS = 1.0
MARKET_LOCAL_ML_CONTEXT_ESTIMATE_SECONDS = 6.0
MARKET_CONTEXT_DEADLINE_RESERVE_SECONDS = 0.25
MARKET_LOCAL_AI_TOOLS_STAGE_GRACE_SECONDS = 2.0
MARKET_SYMBOL_CONTEXT_MAX_SECONDS = 18.0
MARKET_MODEL_COMPLETION_RESERVE_SECONDS = 3.0
MARKET_INSTRUMENT_SHORTLIST_TIMEOUT_SECONDS = 30.0
MARKET_INSTRUMENT_SHORTLIST_WAIT_SECONDS = 8.0
MARKET_INSTRUMENT_REFRESH_BATCH_SIZE = 24
MARKET_INSTRUMENT_REFRESH_QUEUE_LIMIT = 96
AUTHORITATIVE_OUTCOME_FEEDBACK_TIMEOUT_SECONDS = 120.0
AUTHORITATIVE_OUTCOME_FEEDBACK_MAX_ATTEMPTS = 3
AUTHORITATIVE_OUTCOME_FEEDBACK_RETRY_DELAY_SECONDS = 15.0
# A definitive OKX capability rejection (51001 / unsupported execution
# instrument) must not be rediscovered on every market round.  Keep this
# separate from the executor's per-request cache so the ranked candidate pool
# also remembers the negative result and stops wasting analysis slots.
# Demo/live price divergence is retryable, but repeatedly reselecting the same
# symbol every market round wastes the candidate budget. Keep a short cooling
# window while allowing the instrument to be rechecked automatically.
# Contract-fact mismatches and missing execution metadata are also retryable.
# They can be caused by a transient OKX/cache refresh race and must never
# quarantine a symbol for hours merely because one probe was incomplete.
MARKET_SYMBOL_DISCOVERY_TIMEOUT_SECONDS = 8.0
OPEN_POSITIONS_CONTEXT_TIMEOUT_SECONDS = 9.0
MARKET_EXECUTION_COST_FACTS_TIMEOUT_SECONDS = 5.0
MARKET_EXECUTION_COST_FACTS_FALLBACK_TIMEOUT_SECONDS = 12.0
MARKET_SHADOW_SAMPLE_WRITE_TIMEOUT_SECONDS = 2.0
MARKET_ANALYSIS_SELECTION_HISTORY_FEATURE_KEYS = (
    "current_price",
    "entry_activity_volume_ratio",
    "adx_14",
    "returns_5",
    "volatility_20",
)
VECTOR_MEMORY_CONTEXT_CACHE_TTL_SECONDS = 300.0
VECTOR_MEMORY_CONTEXT_CACHE_LIMIT = 128
EXPERT_MEMORY_CONTEXT_CACHE_TTL_SECONDS = 300.0
EXPERT_MEMORY_CONTEXT_CACHE_LIMIT = 128
EXPERT_MEMORY_CONTEXT_REFRESH_CONCURRENCY = 2
MARKET_INDICATOR_PREWARM_TIMEOUT_SECONDS = 9.0
# A background batch contains two candidates and each candidate needs four
# candle horizons. The isolated OKX enrichment lane is bounded, so allow two
# provider waves plus scheduler overhead before declaring the batch unavailable.
MARKET_BACKGROUND_INDICATOR_PREWARM_TIMEOUT_SECONDS = max(
    MARKET_INDICATOR_PREWARM_TIMEOUT_SECONDS * 2.0 + 5.0,
    25.0,
)
MARKET_PREWARMED_FEATURE_REFRESH_TIMEOUT_SECONDS = 3.0
# Background indicator builds share the OKX public-request and indicator
# compute gates with live analysis.  A large batch made the prewarm worker
# compete with executable ticker/orderbook refreshes and caused otherwise
# healthy symbols to hit the per-symbol timeout together.  Keep the worker
# deliberately small; the queue provides fairness and retries without adding
# latency to the live market round.
MARKET_BACKGROUND_PREWARM_BATCH_SIZE = 2
MARKET_BACKGROUND_PREWARM_QUEUE_LIMIT = 64
MARKET_BACKGROUND_PREWARM_INTER_BATCH_SECONDS = 0.75
MARKET_BACKGROUND_PREWARM_FAILURE_BACKOFF_BASE_SECONDS = 30.0
MARKET_BACKGROUND_PREWARM_FAILURE_BACKOFF_MAX_SECONDS = 300.0
# Coverage due symbols must not wait behind the rotating background queue.
# This is a scheduling retry only; the entry contract still requires complete
# execution facts and positive return evidence later in the round.
MARKET_COVERAGE_PRIORITY_PREWARM_MAX_SYMBOLS = 3
MARKET_SYMBOL_ANALYSIS_MIN_SECONDS = 20.0
MARKET_SYMBOL_SCHEDULER_OVERHEAD_SECONDS = 1.0
# Keep the outer watchdog bounded independently from a long user-facing
# decision interval so one slow round cannot starve market rotation.
MARKET_ROUND_WATCHDOG_MAX_SECONDS = 180.0
# Keep enough hard-watchdog headroom for one complete market scheduler round
# plus final persistence/dashboard cleanup. The soft scheduler budget below is
# independent from the configured watchdog knob; a low legacy watchdog must
# not shrink the candidate rotation budget to a fraction of one symbol.
MARKET_ROUND_FINALIZATION_RESERVE_SECONDS = 15.0
# The market loop runs more frequently than the decision interval. Keep one
# round bounded so feature discovery and model work cannot create multi-minute
# gaps for the next rotation. Symbols that do not fit are explicitly deferred
# and remain eligible through the defer tracker.
MARKET_ROUND_SCHEDULER_MAX_SECONDS = 120.0
MARKET_SYMBOL_TIMEOUT_RETRY_COOLDOWN_SECONDS = 90.0
# Keep a bounded observation-only tail while private capability probes warm.
# This is a scheduling limit only: unverified candidates can be analyzed for
# market coverage, but the final entry contract still requires fresh,
# execution-verified instrument facts.  Eight observations fit the existing
# per-round model budget without letting a cold capability cache starve the
# rotating market universe.
MARKET_ANALYSIS_ONLY_FALLBACK_LIMIT = 8
# Keep the single-flight queue above the 75-second entry handoff deadline.
# The final execution boundary refreshes market/account facts before submit.
# Entry risk preparation and exchange submission are independent per-symbol
# after the model decision has completed.  A single-flight gate serialized all
# candidates behind one slow OKX refresh, so a normal market round could
# produce hundreds of decisions but submit only one or two orders.  Keep the
# queue bounded for exchange/API safety while allowing unrelated symbols to
# progress concurrently.
MARKET_ENTRY_PIPELINE_MAX_CONCURRENCY = 4
MARKET_ENTRY_PIPELINE_QUEUE_TIMEOUT_SECONDS = 45.0
MARKET_ENTRY_INSTRUMENT_RECHECK_TIMEOUT_SECONDS = 5.0
MARKET_FINAL_FEATURE_REFRESH_TIMEOUT_SECONDS = 12.0
PAPER_PROFIT_LOCK_SECOND_ATTEMPT_MIN_SECONDS = 40.0
TRAINING_PROCESS_NICE_LEVEL = 10
TRAINING_PROCESS_MAX_WORKERS = 1
TRAINING_STARTUP_GRACE_SECONDS = 180.0
TRAINING_BUSY_RETRY_SECONDS = 30.0
TRAINING_MAX_BUSY_DEFERRAL_SECONDS = 15 * 60.0
AUTO_TRAIN_FAILURE_BACKOFF_MIN_SECONDS = 30 * 60
AUTO_TRAIN_FAILURE_BACKOFF_MAX_SECONDS = 4 * 60 * 60


def _low_priority_training_command(
    command: list[str],
    *,
    platform_name: str | None = None,
    nice_path: str | None = None,
) -> list[str]:
    """Prefer trading latency while allowing training to use idle CPU."""

    selected_platform = platform_name or os.name
    resolved_nice = nice_path if nice_path is not None else shutil.which("nice")
    if selected_platform == "posix" and resolved_nice:
        return [resolved_nice, "-n", str(TRAINING_PROCESS_NICE_LEVEL), *command]
    return list(command)


def _training_process_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the canonical bounded training environment for legacy callers."""

    return _shared_training_process_env(base_env)


async def drain_cancelled_tasks(
    tasks: set[asyncio.Task] | list[asyncio.Task],
    *,
    timeout_seconds: float = PENDING_FEATURE_CANCEL_DRAIN_SECONDS,
) -> None:
    """Cancel slow tasks without letting cancellation cleanup block the round watchdog."""

    pending = [task for task in tasks if not task.done()]
    if not pending:
        return
    for task in pending:
        task.cancel()

    done, still_pending = await asyncio.wait(
        pending,
        timeout=max(float(timeout_seconds), 0.0),
    )
    for task in done:
        try:
            task.result()
        except asyncio.CancelledError:
            continue
        except Exception as exc:
            logger.debug("cancelled task cleanup raised", error=safe_error_text(exc))
            continue
    if still_pending:
        for task in still_pending:
            task.add_done_callback(_consume_task_result)
        logger.warning(
            "cancelled tasks did not drain before timeout; continuing round",
            pending=len(still_pending),
            timeout_seconds=round(max(float(timeout_seconds), 0.0), 3),
        )


def _consume_task_result(task: asyncio.Task) -> None:
    try:
        task.result()
    except (asyncio.CancelledError, Exception):
        return


def _feature_fetch_wave_count(total_count: int, concurrency: int) -> int:
    """Return the number of sequential waves needed by bounded fetches."""

    total = max(int(total_count or 0), 0)
    slots = max(int(concurrency or 0), 1)
    return max(1, math.ceil(total / slots))


def _feature_fetch_batch_timeout_seconds(
    *,
    feature_timeout: float,
    total_count: int,
    concurrency: int,
) -> float:
    """Budget every bounded-concurrency fetch wave plus scheduling overhead."""

    per_wave_timeout = max(float(feature_timeout or 0.0), 1.0)
    return per_wave_timeout * _feature_fetch_wave_count(total_count, concurrency) + 2.0


_analysis_scope_context: ContextVar[str | None] = ContextVar(
    "analysis_scope_context",
    default=None,
)
_analysis_round_id_context: ContextVar[str | None] = ContextVar(
    "analysis_round_id_context",
    default=None,
)

PRE_AGENT_SKILLS_ROLLBACK_MODE = False
AGENT_SKILLS_TRADING_EFFECTS_ENABLED = True
LOCAL_QUANT_PROMPT_ENABLED = True
LOCAL_QUANT_MARKET_PREFILTER_ENABLED = True
OKX_BALANCE_SNAPSHOT_FRESH_SECONDS = 15.0
OKX_BALANCE_SNAPSHOT_STALE_SECONDS = 120.0
OKX_BALANCE_SNAPSHOT_CONTENTION_WAIT_SECONDS = 12.0
# The OKX demo balance endpoint intermittently answers 50001 within a few
# hundred milliseconds while the very next request succeeds.  Retry only that
# fast exchange-side temporary error; a timeout keeps the single-attempt
# budget and the fresh-executor fallback below.
OKX_BALANCE_TRANSIENT_RETRY_ATTEMPTS = 3
OKX_BALANCE_TRANSIENT_RETRY_DELAY_SECONDS = 0.5
MARKET_OPEN_POSITIONS_CONTEXT_TTL_SECONDS = 30.0
NEW_PAIR_PAUSE_CONTEXT_TTL_SECONDS = 5.0
# Shadow maintenance is low priority; keep each market-only batch within the
# shadow collector's 20-second total budget. Native path collection is bounded
# to two concurrent requests and can spend up to one provider timeout per wave,
# so a 25-row batch can cancel unfinished paths before settlement. The recovery
# worker already uses four decisions per bounded pass; use the same size here.
SHADOW_BACKTEST_FOREGROUND_UPDATE_LIMIT = 25
SHADOW_BACKTEST_MARKET_BACKGROUND_UPDATE_LIMIT = 4
SHADOW_BACKTEST_MARKET_RECOVERY_INTERVAL_SECONDS = 300.0
SHADOW_BACKTEST_MARKET_RECOVERY_LOOKBACK_MINUTES = 240
# Each recovery item opens a bounded transaction and creates four horizons.
# A small batch keeps the 15s outer deadline available for normal settlement.
SHADOW_BACKTEST_MARKET_UPDATE_INTERVAL_SECONDS = 5.0
SHADOW_BACKTEST_RECOVERY_TIMEOUT_SECONDS = 15.0
SHADOW_BACKTEST_UPDATE_TIMEOUT_SECONDS = 30.0
TRADING_STARTUP_BACKFILL_TIMEOUT_SECONDS = 20.0
STRATEGY_CONTEXT_IO_CONCURRENCY = 2
STRATEGY_CONTEXT_PERFORMANCE_SNAPSHOT_FRESH_SECONDS = 20.0
STRATEGY_CONTEXT_PERFORMANCE_SNAPSHOT_MAX_STALE_SECONDS = 300.0
STRATEGY_CONTEXT_PERFORMANCE_REFRESH_TIMEOUT_SECONDS = 8.0
CONTINUOUS_MODEL_WEIGHT_EVIDENCE_REFRESH_TIMEOUT_SECONDS = 20.0
STALE_ENTRY_EXPIRE_BACKGROUND_LIMIT_DESCRIPTION = "single_flight_batched_maintenance"
UNCONFIRMED_EXCHANGE_CLOSE_GRACE_SECONDS = 180.0
ENTRY_PRICE_RECHECK_TIMEOUT_SECONDS = 5.0
SYMBOL_SIDE_PROFILE_LOOKBACK = 2000
SYMBOL_PROFIT_PROFILE_LOOKBACK_DAYS = 7.0
LOCAL_ML_TRAINING_PARAMS = DEFAULT_TRADING_PARAMS.local_ml_training
AUTO_SCAN_PARAMS = DEFAULT_TRADING_PARAMS.auto_scan
AUTO_SCAN_ROTATION_POOL_MULTIPLIER = AUTO_SCAN_PARAMS.rotation_pool_multiplier
AUTO_SCAN_ROTATION_POOL_MIN = AUTO_SCAN_PARAMS.rotation_pool_min
AUTO_SCAN_FEATURE_FETCH_POOL_MULTIPLIER = AUTO_SCAN_PARAMS.feature_fetch_pool_multiplier
AUTO_SCAN_FEATURE_FETCH_POOL_MIN = AUTO_SCAN_PARAMS.feature_fetch_pool_min
AUTO_SCAN_FEATURE_FETCH_POOL_MAX = AUTO_SCAN_PARAMS.feature_fetch_pool_max
AUTO_SCAN_FEATURE_FETCH_TIMEOUT_SECONDS = AUTO_SCAN_PARAMS.feature_fetch_timeout_seconds
AUTO_SCAN_FEATURE_FETCH_CONCURRENCY = AUTO_SCAN_PARAMS.feature_fetch_concurrency
ALT_LONG_ALLOWED_SYMBOLS = set(AUTO_SCAN_PARAMS.major_symbols)
MARKET_ANALYSIS_SELECTION_PARAMS = DEFAULT_TRADING_PARAMS.market_analysis_selection
MARKET_ANALYSIS_SELECTION_HISTORY_TIMEOUT_SECONDS = 3.0
# The selector remembers at most one observation per symbol.  Reading several
# thousand JSON projections on every restart adds latency without improving
# coverage for the configured universe, so keep the warm-up bounded.
MARKET_ANALYSIS_SELECTION_HISTORY_MAX_ROWS = 600


class TradingService(ModelTrainingCoordinatorMixin):
    """Central trading orchestrator.

    Main loop:
    1. Fetch latest FeatureVectors for all symbols
    2. Run all AI models against each symbol
    3. Validate decisions through risk engine
    4. Execute approved decisions
    5. Log everything to database
    6. Push updates to dashboard via Redis/pubsub
    """

    def __init__(
        self,
        model_registry: ModelRegistry,
        data_service: DataService,
        redis_client=None,
        model_training_state_store: ModelTrainingStateStore | None = None,
    ) -> None:
        self.models = model_registry
        self.ensemble = EnsembleCoordinator(model_registry)
        self.data_service = data_service
        self.dynamic_capacity = DynamicPositionCapacityPolicy()
        self._current_capacity_context = self.dynamic_capacity.evaluate(open_positions=[]).as_dict()
        self._current_strategy_mode_context: dict[str, Any] = {}
        self.risk_engine = RiskEngine()
        self.market_decision_risk_assessment = MarketDecisionRiskAssessmentPolicy(
            risk_engine=self.risk_engine,
            account_balance_provider=self.get_account_balance,
        )
        self.manual_trade_risk_assessment = ManualTradeRiskAssessmentPolicy(self.risk_engine)
        self.manual_trade_execution_processor = ManualTradeExecutionProcessor(
            decision_logger=self._log_decision,
            decision_count_incrementer=self.increment_decision_count,
            candidate_executor=self._execute_candidate,
            is_paper_provider=lambda: mode_manager.is_paper,
        )
        self.initialize_model_training(model_training_state_store)
        self.ml_signal_service = MLSignalService(
            training_state_store=self.model_training_state_store
        )
        self._local_ml_inference_lock = asyncio.Lock()
        self.local_ai_tools = LocalAIToolsClient()
        self.high_risk_review_service = HighRiskReviewService()
        self.agent_skills = TradingAgentSkillBook()
        self.decision_persistence = DecisionPersistenceService(
            normalize_symbol=self._normalize_position_symbol
        )
        self.decision_reason_recovery = DecisionReasonRecoveryPolicy()
        self.trade_order_log_service = TradeOrderLogService(
            execution_mode_provider=self._get_model_execution_mode
        )
        self.market_decision_result_recorder = MarketDecisionResultRecorder()
        self.redis = redis_client
        from services.trading_control_command_queue import TradingControlCommandQueue

        self.trading_control_commands = TradingControlCommandQueue()
        self.execution_result_classifier = ExecutionResultClassifier()
        self.execution_result_factory = ExecutionResultFactory()
        self.open_positions_execution_applier = OpenPositionsExecutionApplier(
            normalize_symbol=self._normalize_position_symbol,
            is_exit_progress_execution=self.is_exit_progress_execution,
        )
        self.entry_symbol_universe = EntrySymbolUniversePolicy(self._normalize_position_symbol)
        self.market_analysis_service = MarketAnalysisService(
            run_once_provider=self.run_once,
            is_running_provider=self.is_running,
            time_budget_provider=self.market_round_watchdog_seconds,
        )
        self.position_review_service = PositionReviewService(
            run_once_provider=self.run_once,
            is_running_provider=self.is_running,
            loop_stage_setter=self.set_loop_stage,
            sl_tp_enforcer=self.enforce_sl_tp_for_position_review,
            open_positions_context_provider=self.open_positions_context_for_position_review,
            position_reviewer=self.review_open_positions_for_position_service,
            analysis_symbol_claimer=self.claim_analysis_symbol,
            symbol_normalizer=self.normalize_position_symbol,
            candidate_executor=self.execute_position_review_candidate,
            decision_stage_recorder=self.record_and_persist_decision_stage,
            decision_reason_marker=self.mark_decision_reason,
            timeout_provider=self.position_review_stage_timeout_seconds,
            round_watchdog_provider=self.position_round_watchdog_seconds,
        )
        # Entry candidates are already deduplicated per symbol and guarded by
        # the bounded market-entry pipeline. A process-wide single-flight lock
        # here serialized every candidate across risk preparation, private
        # account reads, and exchange submission, so four upstream workers
        # still produced one real execution at a time. Keep execution writes
        # bounded, but allow unrelated symbols to progress concurrently.
        self._execution_lock = asyncio.Semaphore(MARKET_ENTRY_PIPELINE_MAX_CONCURRENCY)
        self.exit_execution_singleflight = ExitExecutionSingleFlightService()
        self.entry_execution_pipeline = EntryExecutionPipeline(lambda: self.entry_policy)
        self.exit_execution_pipeline = ExitExecutionPipeline(lambda: self.exit_policy)
        self.execution_service = ExecutionService(
            execution_lock=self._execution_lock,
            paper_entry_lock=asyncio.Lock(),
            risk_event_logger=self.log_risk_event,
            model_execution_mode_provider=self.get_model_execution_mode,
            decision_stage_recorder=self.record_and_persist_decision_stage,
            decision_reason_marker=self.mark_decision_reason,
            decision_raw_response_marker=self.mark_decision_raw_response,
            position_review_alert_context_provider=self.position_review_alert_context,
            position_review_risk_result_logger=self.log_position_review_risk_result,
            duplicate_decision_order_reason_provider=self.duplicate_decision_order_reason,
            exit_decision_claimer=self.decision_persistence.claim_exit_execution,
            okx_executor_provider=self.get_okx_executor_for_mode,
            allocated_order_balance_provider=self.allocated_order_balance,
            rejected_execution_result_factory=self.rejected_execution_result,
            execution_leverage_summary_attacher=self.attach_execution_leverage_summary,
            execution_reason_provider=self.execution_reason_from_result,
            pending_execution_marker=self.mark_decision_pending_execution,
            trade_logger=self.log_trade,
            exchange_confirmed_checker=self.is_exchange_confirmed_execution,
            exit_progress_checker=self.is_exit_progress_execution,
            no_exchange_position_result_checker=self.result_has_no_exchange_position,
            trade_count_incrementer=self.increment_trade_count,
            position_execution_persister=self.persist_position_from_execution,
            position_protection_rebalancer=self.rebalance_position_protection_after_exit,
            order_fact_recovery_trigger=self.request_okx_order_fact_recovery,
            open_positions_execution_applier=self.apply_execution_to_open_positions,
            decision_executed_marker=self.mark_decision_executed,
            account_update_persister=self.persist_account_update,
            account_balance_provider=self.get_account_balance,
            decision_outcome_marker=self.mark_decision_outcome,
            entry_policy_evaluator=self.evaluate_entry_execution_policy,
            exit_policy_evaluator=self.exit_execution_pipeline.evaluate,
            execution_skills_provider=self.execution_agent_skills,
            execution_skills_attacher=self.attach_execution_agent_skills,
            execution_skills_block_reason_provider=self.execution_agent_skill_block_reason,
            position_reconciler=self.reconcile_positions_for_execution,
            open_positions_context_provider=self.open_positions_context_for_execution,
            matching_exit_local_position_checker=self.has_matching_local_exit_position,
            matching_exit_exchange_position_checker=(
                self.has_matching_exchange_exit_position_for_execution
            ),
            trade_notional_recorder=self.record_executed_trade_notional,
            exit_execution_singleflight=self.exit_execution_singleflight,
            production_trade_gate_provider=self.production_trade_gate_snapshot,
            entry_instrument_unavailable_marker=self._remember_unavailable_entry_symbol,
        )
        self._exchange_reconcile_lock = asyncio.Lock()
        self.position_protection_fallback = PositionProtectionFallbackPolicy(self._safe_float)
        self.position_group_aggregator = PositionGroupAggregator(
            normalize_symbol=self._normalize_position_symbol,
            float_parser=self._safe_float,
            default_model_name=ENSEMBLE_TRADER_NAME,
        )
        self.position_profit_peaks = PositionProfitPeakTracker(
            symbol_normalizer=self._normalize_position_symbol,
            float_parser=self._safe_float,
        )
        self.position_profit_peak_context = PositionProfitPeakContextPolicy(
            normalize_symbol=self._normalize_position_symbol,
            aggregate_position_group=self.position_group_aggregator.aggregate,
            position_peak_key=self.position_profit_peaks.key,
            position_peaks_provider=lambda: self.position_profit_peaks.peaks,
            default_model_name=ENSEMBLE_TRADER_NAME,
        )
        self.position_snapshot_syncer = PositionSnapshotSyncer(self._safe_float)
        self.position_time = PositionTimeParser()
        self.position_review_defer_tracker = PositionReviewDeferTracker()
        self.position_review_entry_guard = PositionReviewEntryGuardPolicy()
        self.position_review_fast_scan_hold = PositionReviewFastScanHoldPolicy()
        self.position_review_grouping = PositionReviewGroupingPolicy()
        self.position_review_outcome = PositionReviewOutcomePolicy()
        self.position_review_result_recorder = PositionReviewResultRecorder(
            outcome_policy=self.position_review_outcome,
            decision_reason_marker=self._mark_decision_reason,
            decision_raw_response_marker=self._mark_decision_raw_response,
            risk_result_logger=self.log_position_review_risk_result,
        )
        self.position_review_fast_scan_recorder = PositionReviewFastScanRecorder(
            default_model_name=ENSEMBLE_TRADER_NAME,
            normalize_symbol=self._normalize_position_symbol,
            urgent_exit_checker=self._is_urgent_position_exit_scan,
            portfolio_symbol_context_provider=self._portfolio_profit_protection_symbol_context,
            position_skills_provider=self.agent_skills.position_skills,
            agent_skills_summary_provider=self.agent_skills.summary,
            defer_count_provider=self.position_review_defer_tracker.count,
            defer_count_applier=self.position_review_defer_tracker.apply_plan_count,
            model_execution_mode_provider=self._get_model_execution_mode,
            decision_logger=self._log_decision,
            decision_reason_marker=self._mark_decision_reason,
            result_recorder=self.position_review_result_recorder,
            hold_policy=self.position_review_fast_scan_hold,
        )
        self.position_review_risk_assessment = PositionReviewRiskAssessmentPolicy(self.risk_engine)
        self.position_review_risk_alert_policy = PositionReviewRiskAlertPolicy(
            float_parser=self._safe_float,
            text_shortener=self._short_text,
            action_labeler=self._action_label_text,
        )
        self.market_value_reader = MarketValueReader()
        self.entry_market_data_quality = EntryMarketDataQualityPolicy(
            market_value_reader=self.market_value_reader.read,
        )
        self.entry_market_llm_prefilter = EntryMarketLLMPrefilterPolicy(
            self.entry_market_data_quality.observation_blocker
        )
        self.memory_position_store = MemoryPositionStore(
            paper_executor_provider=lambda: self.paper_executor,
            symbol_normalizer=self._normalize_position_symbol,
        )
        self.expert_memory_service = ExpertMemoryService()
        self.position_review_decision_service = PositionReviewDecisionService(
            default_model_name=ENSEMBLE_TRADER_NAME,
            expert_memory_context_provider=self.expert_memory_service.context,
            ml_signal_predictor=self._local_ml_signal_context,
            local_ai_tools_context_provider=self._local_ai_tools_context,
            position_skills_provider=self.agent_skills.position_skills,
            agent_skills_attacher=self.agent_skills.attach,
            ensemble_decider=self.ensemble.decide,
            model_provider=self.models.get,
            pre_agent_skills_rollback=PRE_AGENT_SKILLS_ROLLBACK_MODE,
            local_quant_prompt_enabled=LOCAL_QUANT_PROMPT_ENABLED,
        )
        self.daily_performance_service = DailyPerformanceService()
        self.daily_side_performance_service = DailySidePerformanceService()
        self.symbol_side_performance_service = SymbolSidePerformanceService(
            normalize_symbol=self._normalize_position_symbol,
            lookback_limit=SYMBOL_SIDE_PROFILE_LOOKBACK,
            lookback_days=SYMBOL_PROFIT_PROFILE_LOOKBACK_DAYS,
        )
        self.strategy_context_performance_service = StrategyContextPerformanceService(
            daily_performance=self.daily_performance_service,
            daily_side_performance=self.daily_side_performance_service,
            symbol_side_performance=self.symbol_side_performance_service,
        )
        self.position_margin_calculator = PositionMarginCalculator()
        self.exchange_backed_position_provider = ExchangeBackedPositionProvider()
        self.exchange_position_state = ExchangePositionStatePolicy()
        self.execution_allocation_service = ExecutionAllocationService(
            balance_snapshot_provider=self._get_okx_balance_snapshot_for_mode,
            active_executor_provider=self.active_okx_for_mode,
            exchange_position_open_checker=self.exchange_position_state.is_open,
            symbol_normalizer=self._normalize_position_symbol,
        )
        self.account_accounting_service = AccountAccountingService(
            balance_snapshot_provider=self._get_okx_balance_snapshot_for_mode,
            allocation_state_provider=self.execution_allocation_state,
            model_execution_mode_provider=self._get_model_execution_mode,
        )
        self.exchange_protection_map_provider = ExchangeProtectionMapProvider(
            symbol_normalizer=self._normalize_position_symbol,
            position_open_checker=self.exchange_position_state.is_open,
            float_parser=self._safe_float,
        )
        self.exchange_close_fill_finder = ExchangeCloseFillFinder(
            paper_okx_provider=self.paper_okx_for_reconciliation,
            float_parser=self._safe_float,
            datetime_from_ms_parser=self.position_time.datetime_from_ms,
        )
        self.entry_fee_provider = EntryFeeProvider()
        self.position_execution_persistence = PositionExecutionPersistenceService(
            exchange_confirmed_checker=self.is_exchange_confirmed_execution,
            exit_progress_checker=self.is_exit_progress_execution,
            exchange_backed_id_provider=self.exchange_backed_position_provider.ids,
            entry_fee_provider=self.entry_fee_provider.entry_fee_for_position,
            proportional_fee=self.entry_fee_provider.proportional_fee,
            trade_reflection_recorder=self.record_trade_reflection_in_session,
            position_peak_remover=self.position_profit_peaks.remove,
        )
        self.okx_sync_service = OkxSyncService(
            exchange_reconcile_lock=self._exchange_reconcile_lock,
            round_error_recorder=self.record_round_error,
            symbol_normalizer=self._normalize_position_symbol,
            model_execution_mode_provider=self._get_model_execution_mode,
            okx_executor_provider=self._get_okx_executor_for_mode,
            float_parser=self._safe_float,
            active_okx_provider=self.active_okx_for_current_mode,
            paper_okx_provider=self.paper_okx_for_reconciliation,
            exchange_position_open_checker=self.exchange_position_state.is_open,
            exchange_protection_map_provider=self.exchange_protection_map_provider.fetch,
            position_protection_fallback_provider=(
                self.position_protection_fallback.protection_from_decision
            ),
            position_profit_peak_recorder=self.record_position_profit_peak,
            position_age_minutes_provider=self.position_time.position_age_minutes,
            position_profit_peak_pruner=self.prune_position_profit_peaks,
            local_position_snapshot_syncer=self.position_snapshot_syncer.sync,
            datetime_from_ms_parser=self.position_time.datetime_from_ms,
            exchange_close_fill_finder=self.exchange_close_fill_finder.find,
            exchange_close_fill_batch_finder=self.exchange_close_fill_finder.find_many,
            fresh_feature_vector_provider=self.fresh_feature_vector_for_price_recheck,
            market_value_reader=self.market_value_reader.read,
            entry_fee_provider=self.entry_fee_provider.entry_fee_for_position,
            exchange_sync_close_decision_logger=self.log_exchange_sync_close_decision,
            trade_reflection_recorder=self.record_trade_reflection_in_session,
            position_margin_calculator=self.position_margin_calculator.margin,
            memory_position_remover=self.memory_position_store.remove_open_position,
            account_equity_provider=self._get_okx_balance_snapshot_for_mode,
            order_fact_recovery_trigger=self.request_okx_order_fact_recovery,
        )
        self.okx_order_fact_sync_factory = OkxOrderFactSyncService
        self._okx_order_fact_sync_isolated_runner = self._run_okx_order_fact_sync_subprocess
        self.okx_settlement_fact_sync_factory = OkxSettlementFactSyncService
        self.okx_position_settlement_sync_factory = OkxPositionSettlementSyncService
        self.exit_position_matcher = ExitPositionMatcher(self._normalize_position_symbol)
        self.exit_position_snapshot = ExitPositionSnapshotPolicy(self.okx_sync_service)
        self.forced_exit_policy = ForcedExitPolicy()
        self.portfolio_profit_protection = PortfolioProfitProtectionPolicy(
            normalize_symbol=self._normalize_position_symbol,
            default_model_name=ENSEMBLE_TRADER_NAME,
        )
        self.position_review_priority = PositionReviewPriorityPolicy(
            normalize_symbol=self._normalize_position_symbol,
            position_peak_key=self.position_profit_peaks.key,
            position_peaks_provider=lambda: self.position_profit_peaks.peaks,
        )
        self.position_review_batch = PositionReviewBatchPolicy(
            urgent_exit_checker=self._is_urgent_position_exit_scan,
        )
        self.analysis_budget = AnalysisBudgetPolicy(
            normalize_symbol=self._normalize_position_symbol,
            open_position_group_counter=self.entry_symbol_universe.open_position_group_count,
            portfolio_profit_context_provider=self._portfolio_profit_protection_context,
            position_review_scanner=self._scan_position_review_groups,
            urgent_exit_checker=self._is_urgent_position_exit_scan,
            default_model_name=ENSEMBLE_TRADER_NAME,
        )
        self.fast_risk_exit_execution_processor = FastRiskExitExecutionProcessor(
            model_execution_mode_provider=self._get_model_execution_mode,
            decision_logger=self._log_decision,
            decision_count_incrementer=self.increment_decision_count,
            candidate_executor=self._execute_candidate,
            exchange_confirmed_checker=self._is_exchange_confirmed_execution,
            exit_progress_checker=self._is_exit_progress_execution,
            profit_exit_recorder=self.position_profit_peaks.remember_profit_exit,
            risk_event_logger=self._log_risk_event,
            rejected_execution_factory=self._rejected_execution_result,
            trade_logger=self._log_trade,
            decision_reason_marker=self._mark_decision_reason,
            execution_reason_provider=self._execution_reason_from_result,
        )
        self.decision_freshness = DecisionFreshnessPolicy(self.forced_exit_policy.is_forced_exit)
        self.entry_priority = EntryExecutionPriorityPolicy()
        self.model_contribution_performance_service = ModelContributionPerformanceService(
            lookback_days=SYMBOL_PROFIT_PROFILE_LOOKBACK_DAYS,
        )
        self.continuous_model_weight_evidence_service = ContinuousModelWeightEvidenceService()
        self.continuous_model_weight_policy = ContinuousModelWeightPolicy()
        self._continuous_model_weight_snapshot_cache: dict[str, dict[str, Any]] = {}
        self.entry_opportunity_score = EntryOpportunityScoringPolicy(
            normalize_symbol=self._normalize_position_symbol,
            annotate_decision_source=self._annotate_decision_source,
        )
        self.same_symbol_reentry_guard = SameSymbolReentryGuard()
        self.entry_capacity = EntryCapacityPolicy(self._normalize_position_symbol)
        self.entry_position_exposure = EntryPositionExposurePolicy()
        self.entry_market_regime = EntryMarketRegimePolicy()
        self.entry_market_regime_context = EntryMarketRegimeContextPolicy(
            self._is_valid_feature_vector,
        )
        self.entry_direction_competition = EntryDirectionCompetitionPolicy()
        self.entry_strategy_mode_context = EntryStrategyModeContextPolicy()
        self.strategy_learning_service = StrategyLearningService()
        self.entry_suspicious_symbol = EntrySuspiciousSymbolPolicy(self._normalize_position_symbol)
        self.entry_feature_ranker = EntryFeatureRankerPolicy(
            suspicious_symbol_reason=self.entry_suspicious_symbol.reason,
            major_symbols=frozenset(ALT_LONG_ALLOWED_SYMBOLS),
        )
        self.market_analysis_selector = MarketAnalysisSelectionPolicy(
            normalize_symbol=self._normalize_position_symbol,
            advantage_scorer=self._feature_opportunity_score,
            params=MARKET_ANALYSIS_SELECTION_PARAMS,
        )
        self._market_analysis_selection_history_task: asyncio.Task | None = None
        self._market_analysis_selection_history_mode: str | None = None
        self._last_market_analysis_selection_diagnostics: dict[str, Any] = {}
        self.market_analysis_defer_tracker = MarketAnalysisDeferTracker(
            normalize_symbol=self._normalize_position_symbol,
        )
        self._market_indicator_prewarm_queue: list[str] = []
        self._market_indicator_prewarm_task: asyncio.Task | None = None
        self._market_indicator_prewarm_last_diagnostics: dict[str, Any] = {}
        self._market_indicator_prewarm_backoff: dict[str, dict[str, Any]] = {}
        self._vector_memory_context_cache: dict[str, dict[str, Any]] = {}
        self._vector_memory_context_tasks: dict[str, asyncio.Task] = {}
        self._expert_memory_context_cache: dict[str, dict[str, Any]] = {}
        self._expert_memory_context_tasks: dict[str, asyncio.Task] = {}
        self._expert_memory_context_refresh_semaphore = asyncio.Semaphore(
            EXPERT_MEMORY_CONTEXT_REFRESH_CONCURRENCY
        )
        self._market_timeout_retry_not_before: dict[str, datetime] = {}
        self.entry_opportunity_gate = EntryOpportunityGatePolicy(
            suspicious_symbol_policy=self.entry_suspicious_symbol,
        )
        self.entry_profit_risk_sizing = EntryProfitRiskSizingPolicy(
            allocated_order_balance=self.allocated_order_balance,
            exchange_risk_facts=self.entry_exchange_risk_facts,
        )
        self._open_positions_context_cache: dict[str, Any] = {}
        self._open_positions_context_refresh_task: asyncio.Task | None = None
        self._new_pair_pause_context_cache: dict[str, Any] = {}
        self._new_pair_pause_context_refresh_task: asyncio.Task | None = None
        self.shadow_backtest_service = ShadowBacktestService(
            latest_price_provider=self._latest_price_for_symbol,
            symbol_normalizer=self._normalize_position_symbol,
            float_parser=self._safe_float,
            execution_cost_facts_provider=self._market_execution_cost_facts,
            latest_market_fact_provider=self.data_service.get_latest_market_fact,
            price_path_provider=self.data_service.verify_market_fact_path,
            historical_market_path_provider=self.data_service.get_historical_shadow_market_path,
        )
        self.stale_entry_candidate_expirer = StaleEntryCandidateExpirer(self._safe_float)
        self.decision_final_state_ensurer = DecisionFinalStateEnsurer(
            execution_reason_unusable_checker=self._execution_reason_is_unusable,
            execution_reason_recoverer=self._recover_execution_reason_from_decision_row,
            model_execution_mode_provider=self._get_model_execution_mode,
        )
        self.entry_price_guard = EntryPriceGuardPolicy(
            fresh_feature_provider=self._fresh_feature_vector_for_price_recheck,
            market_data_quality_reason_provider=self.entry_market_data_quality.reason,
            decision_age_seconds_provider=self.decision_freshness.decision_age_seconds,
            pre_order_execution_facts_provider=self.pre_order_execution_facts,
        )
        self.entry_policy = EntryPolicy(
            decision_freshness=self.decision_freshness,
            entry_priority=self.entry_priority,
            entry_opportunity_score=self.entry_opportunity_score,
            entry_profit_risk_sizing=self.entry_profit_risk_sizing,
            entry_price_guard=self.entry_price_guard,
            entry_opportunity_gate=self.entry_opportunity_gate,
            same_symbol_reentry_guard=self.same_symbol_reentry_guard,
            high_risk_review_gate=EntryHighRiskReviewGatePolicy(
                reviewer=self.high_risk_review_service,
                allocation_state_provider=self.execution_allocation_state,
            ),
        )
        self.entry_candidate_queue = EntryCandidateQueuePolicy(
            score_candidate=self.entry_policy.score_candidate,
            wait_sort_reason=self.entry_policy.wait_sort_reason,
        )
        self.entry_candidate_filter = EntryCandidateFilterPolicy(
            gate_reason=self._entry_gate_reason_with_market_boundary,
            market_regime_reason=self.entry_market_regime.reason,
            capacity_reason=self.entry_capacity.reason,
            reserve_capacity=self.entry_capacity.reserve_slot,
        )
        self.entry_immediate_execution = EntryImmediateExecutionPlanner(
            immediate_reason_provider=self.entry_policy.immediate_execution_reason,
            capacity_reason_provider=self.entry_capacity.reason,
            capacity_reserver=self.entry_capacity.reserve_slot,
        )
        self.market_auto_entry_processor = MarketAutoEntryProcessor(
            score_candidate=self.entry_policy.score_candidate,
            gate_reason=self._entry_gate_reason_with_market_boundary,
            immediate_execution=self.entry_immediate_execution,
            annotate_candidate_selection=self._annotate_candidate_selection,
            mark_decision_raw_response=self._mark_decision_raw_response,
            mark_decision_reason=self._mark_decision_reason,
            mark_decision_pending_execution=self._mark_decision_pending_execution,
            result_recorder=self.market_decision_result_recorder,
            set_loop_stage=self._set_market_entry_pipeline_stage,
            candidate_executor=self._execute_candidate,
            final_state_ensurer=self.decision_final_state_ensurer.ensure,
            capacity_releaser=self.entry_capacity.release_slot,
            pre_execution_capacity_reason=self.entry_capacity.reason,
            execution_confirmed_checker=self._is_exchange_confirmed_execution,
        )
        self.market_queued_entry_processor = MarketQueuedEntryProcessor(
            normalize_symbol=self._normalize_position_symbol,
            analysis_symbol_claimer=self._try_claim_analysis_symbol,
            annotate_candidate_selection=self._annotate_candidate_selection,
            mark_decision_raw_response=self._mark_decision_raw_response,
            mark_decision_reason=self._mark_decision_reason,
            mark_decision_pending_execution=self._mark_decision_pending_execution,
            result_recorder=self.market_decision_result_recorder,
            model_execution_mode_provider=self._get_model_execution_mode,
            set_loop_stage=self._set_loop_stage,
            candidate_executor=self._execute_candidate,
            final_state_ensurer=self.decision_final_state_ensurer.ensure,
            capacity_releaser=self.entry_capacity.release_slot,
            execution_confirmed_checker=self._is_exchange_confirmed_execution,
        )
        self.pending_exit_recovery_processor = PendingExitDecisionRecoveryProcessor(
            set_loop_stage=self._set_loop_stage,
            candidate_executor=self._execute_candidate,
        )
        self.entry_candidate_evidence = EntryCandidateEvidencePolicy(
            model_name=ENSEMBLE_TRADER_NAME,
            score_candidate=self.entry_policy.score_candidate,
            feature_opportunity_score=self._feature_opportunity_score,
        )
        self.exit_policy = ExitPolicy(
            exit_position_matcher=self.exit_position_matcher,
            exit_position_snapshot=self.exit_position_snapshot,
        )
        self.position_review_decision_processor = PositionReviewDecisionProcessor(
            entry_guard=self.position_review_entry_guard,
            entry_capacity=self.entry_capacity,
            risk_assessment=self.position_review_risk_assessment,
            result_recorder=self.position_review_result_recorder,
            candidate_executor=self._execute_candidate,
            final_state_ensurer=self.decision_final_state_ensurer.ensure,
            account_balance_provider=self.get_account_balance,
            entry_risk_contract_preparer=self._prepare_entry_for_hard_risk,
            open_positions_refresher=self.open_positions_context_for_execution,
        )

        # Executors: paper routes to OKX demo, live routes to OKX real.
        self.paper_executor: PaperExecutor | None = None
        self._okx_paper: OKXExecutor | None = None
        self._okx_live: OKXExecutor | None = None
        self._model_execution_modes: dict[str, str] = {}  # model_name -> "paper"/"live"

        self._running = False
        self._decision_count = 0
        self._trade_count = 0
        self._recent_decisions: list[dict] = []
        self._recent_executions: list[dict] = []
        self._market_entry_pipeline_tasks: dict[str, asyncio.Task] = {}
        self._market_entry_pipeline_semaphore = asyncio.Semaphore(
            MARKET_ENTRY_PIPELINE_MAX_CONCURRENCY
        )
        self._market_entry_pipeline_stage = "idle"
        self._market_entry_pipeline_stage_updated_at: datetime | None = None
        self._start_time: datetime | None = None
        self._current_stage = "idle"
        self._last_round_started_at: datetime | None = None
        self._last_round_finished_at: datetime | None = None
        self._last_market_round_started_at: datetime | None = None
        self._last_market_round_finished_at: datetime | None = None
        self._last_position_round_started_at: datetime | None = None
        self._last_position_round_finished_at: datetime | None = None
        self._last_round_error: str | None = None
        self._last_market_candidate_funnel: dict[str, Any] = {}
        self._last_market_round_summary: dict[str, Any] = {}
        self._analysis_runtime: dict[str, _AnalysisRuntimeState] = {
            "market": _AnalysisRuntimeState(),
            "position": _AnalysisRuntimeState(),
            "full": _AnalysisRuntimeState(),
        }
        self._pnl_history: dict[str, list[dict]] = {}  # model_name -> [{time, equity}, ...]
        self._new_pair_pause_reasons: dict[str, str] = {}
        # Entry execution may be paused while market observation must continue.
        # Keep this state separate from new-pair analysis pauses so dashboards
        # and training can distinguish "do not open" from "do not analyze".
        self._entry_pause_reasons: dict[str, str] = {}
        self._okx_balance_snapshot_cache: dict[str, dict[str, Any]] = {}
        self._okx_balance_snapshot_locks: dict[str, asyncio.Lock] = {}
        self._okx_balance_snapshot_refresh_tasks: dict[str, asyncio.Task] = {}
        self._okx_executor_init_locks: dict[str, asyncio.Lock] = {
            "paper": asyncio.Lock(),
            "live": asyncio.Lock(),
        }
        self._okx_executor_init_tasks: dict[str, asyncio.Task] = {}
        self._shadow_backtest_update_task: asyncio.Task | None = None
        self._shadow_backtest_update_last_started_at: datetime | None = None
        self._shadow_backtest_update_last_finished_at: datetime | None = None
        self._shadow_backtest_update_last_count: int | None = None
        self._shadow_backtest_update_last_error: str | None = None
        self._shadow_backtest_update_success_count = 0
        self._shadow_backtest_update_failure_count = 0
        self._shadow_backtest_market_next_allowed_at: datetime | None = None
        self._shadow_backtest_market_throttled_count = 0
        self._market_shadow_sample_write_success_count = 0
        self._market_shadow_sample_write_failure_count = 0
        self._market_shadow_sample_write_last_finished_at: datetime | None = None
        self._market_shadow_sample_write_last_error: str | None = None
        self._market_shadow_sample_queue: asyncio.Queue[dict[str, Any]] | None = None
        self._market_shadow_sample_worker_task: asyncio.Task | None = None
        self._market_shadow_sample_queue_enqueued_count = 0
        self._market_shadow_sample_queue_dropped_count = 0
        self._market_shadow_sample_recovery_last_result: dict[str, Any] | None = None
        self._market_shadow_sample_recovery_last_started_at: datetime | None = None
        self._market_shadow_sample_recovery_next_allowed_at: datetime | None = None
        self._market_shadow_sample_recovery_throttled_count = 0
        self._stale_entry_expire_task: asyncio.Task | None = None
        self._stale_entry_expire_last_started_at: datetime | None = None
        self._stale_entry_expire_last_finished_at: datetime | None = None
        self._stale_entry_expire_last_count: int | None = None
        self._stale_entry_expire_last_error: str | None = None
        self._stale_entry_expire_success_count = 0
        self._stale_entry_expire_failure_count = 0
        self._position_review_cursor = 0
        self._position_review_priority_cursor = 0
        self._paper_profit_lock_attempts: dict[tuple[str, str, str], datetime] = {}
        self._auto_scan_feature_cursor = 0
        # Symbols admitted only to widen market observation must never be
        # treated as entry candidates later in the same round.  Keep this
        # runtime set separate from feature vectors so model prompts can still
        # inspect the market without granting execution permission.
        self._market_analysis_only_symbols: set[str] = set()
        self._verified_entry_symbols_by_mode: dict[str, set[str]] = {
            "paper": set(),
            "live": set(),
        }
        self._unavailable_entry_symbols_by_mode: dict[str, dict[str, dict[str, Any]]] = {
            "paper": {},
            "live": {},
        }
        self._entry_unavailable_cache_persist_enabled = True
        self._load_unavailable_entry_symbol_cache()
        self._market_instrument_refresh_status_by_mode: dict[str, dict[str, Any]] = {}
        self._market_instrument_refresh_tasks: dict[str, asyncio.Task] = {}
        self._market_instrument_refresh_queue_by_mode: dict[str, list[str]] = {
            "paper": [],
            "live": [],
        }
        self._active_analysis_symbols: set[str] = set()
        self._analysis_symbol_lock = asyncio.Lock()
        self._market_analysis_task: asyncio.Task | None = None
        self._position_analysis_task: asyncio.Task | None = None
        self._runtime_heartbeat_task: asyncio.Task | None = None
        self._okx_authoritative_sync_task: asyncio.Task | None = None
        self._okx_order_fact_sync_task: asyncio.Task | None = None
        self._okx_order_fact_sync_last_started_at: datetime | None = None
        self._okx_order_fact_sync_last_finished_at: datetime | None = None
        self._okx_order_fact_discovery_last_attempt_at: datetime | None = None
        self._okx_order_fact_discovery_last_finished_at: datetime | None = None
        self._okx_order_fact_sync_last_row: dict[str, Any] | None = None
        self._okx_order_fact_sync_last_error: str | None = None
        self._okx_order_fact_sync_success_count = 0
        self._okx_order_fact_sync_failure_count = 0
        self._okx_settlement_fact_sync_task: asyncio.Task | None = None
        self._okx_settlement_fact_sync_last_started_at: datetime | None = None
        self._okx_settlement_fact_sync_last_finished_at: datetime | None = None
        self._okx_settlement_fact_sync_last_row: dict[str, Any] | None = None
        self._okx_settlement_fact_sync_last_error: str | None = None
        self._okx_settlement_fact_sync_success_count = 0
        self._okx_settlement_fact_sync_deferred_count = 0
        self._okx_settlement_fact_sync_failure_count = 0
        self._authoritative_outcome_feedback_task: asyncio.Task | None = None
        self._authoritative_outcome_feedback_last_started_at: datetime | None = None
        self._authoritative_outcome_feedback_last_finished_at: datetime | None = None
        self._authoritative_outcome_feedback_last_result: dict[str, Any] | None = None
        self._authoritative_outcome_feedback_last_error: str | None = None
        self._authoritative_outcome_feedback_scheduled_count = 0
        self._authoritative_outcome_feedback_coalesced_count = 0
        self._okx_position_settlement_sync_task: asyncio.Task | None = None
        self._okx_position_settlement_sync_last_started_at: datetime | None = None
        self._okx_position_settlement_sync_last_finished_at: datetime | None = None
        self._okx_position_settlement_sync_last_row: dict[str, Any] | None = None
        self._okx_position_settlement_sync_last_error: str | None = None
        self._okx_position_settlement_sync_success_count = 0
        self._okx_position_settlement_sync_failure_count = 0
        self._okx_lifecycle_fragment_repair_task: asyncio.Task | None = None
        self._okx_lifecycle_fragment_repair_last_started_at: datetime | None = None
        self._okx_lifecycle_fragment_repair_last_finished_at: datetime | None = None
        self._okx_lifecycle_fragment_repair_last_row: dict[str, Any] | None = None
        self._okx_lifecycle_fragment_repair_last_error: str | None = None
        self._okx_lifecycle_fragment_repair_success_count = 0
        self._okx_lifecycle_fragment_repair_failure_count = 0
        self._okx_authoritative_sync_started_at: datetime | None = None
        self._okx_authoritative_sync_last_success_at: datetime | None = None
        self._okx_authoritative_sync_last_failure_at: datetime | None = None
        self._okx_authoritative_sync_last_error: str | None = None
        self._okx_authoritative_sync_last_duration_seconds: float | None = None
        self._okx_authoritative_sync_last_result_count: int | None = None
        self._okx_authoritative_sync_last_result_kinds: dict[str, int] = {}
        self._okx_authoritative_sync_last_requires_attention_count: int = 0
        self._okx_authoritative_sync_last_degraded_count: int = 0
        self._okx_authoritative_sync_last_samples: list[dict[str, Any]] = []
        self._okx_authoritative_sync_success_count = 0
        self._okx_authoritative_sync_failure_count = 0
        self._strategy_learning_context_cache: dict[str, Any] = {}
        self._strategy_learning_context_refresh_tasks: dict[str, asyncio.Task] = {}

    def is_running(self) -> bool:
        """Expose lifecycle state without coupling loop services to private fields."""

        return bool(getattr(self, "_running", False))

    def set_loop_stage(self, stage: str) -> None:
        """Set loop stage through an explicit analysis-service boundary."""

        self._set_loop_stage(stage)

    def position_review_stage_timeout_seconds(self) -> float:
        """Return the configured hard boundary for one position-review stage."""

        return max(
            10.0,
            self.market_model_inference_timeout_seconds()
            + float(settings.local_ai_tools_timeout_seconds or 0.0),
        )

    @staticmethod
    def _ensemble_expert_count() -> int:
        configured = settings.get_fixed_ai_models(include_empty=True)
        count = sum(
            1
            for item in configured
            if item.get("name") != DECISION_MAKER_NAME and item.get("enabled", True)
        )
        return max(count, 1)

    def _independent_expert_window_seconds(self) -> float:
        """Cover every expert queue batch admitted by the global LLM semaphore."""

        if self._target_qwen_single_call_route():
            return 0.0
        expert_count = self._ensemble_expert_count()
        concurrency = max(int(settings.ai_llm_concurrency or expert_count), 1)
        queue_batches = max(math.ceil(expert_count / concurrency), 1)
        return (
            max(
                float(settings.ai_expert_timeout_seconds or 0.0),
                MARKET_SYMBOL_ANALYSIS_MIN_SECONDS,
            )
            * queue_batches
        )

    @staticmethod
    def _target_qwen_single_call_route() -> bool:
        """Return whether all enabled expert slots share the fixed local carrier."""

        if not bool(settings.ai_batch_experts_enabled):
            return False
        expert_rows = [
            row
            for row in settings.get_fixed_ai_models(include_empty=True)
            if isinstance(row, dict)
            and row.get("name") != DECISION_MAKER_NAME
            and row.get("enabled", True)
        ]
        return bool(expert_rows) and all(
            str(row.get("model") or "").strip().lower() == "qwen3.8-27b" for row in expert_rows
        )

    def market_round_time_budget_seconds(
        self,
        strategy_context: dict[str, Any] | None = None,
        market_symbol_count: int | None = None,
    ) -> float:
        """Return the soft per-round scan budget used inside market analysis."""

        settings.refresh_runtime_env()
        interval = max(10.0, float(settings.decision_interval_seconds or 60))
        base_budget = max(8.0, interval * 0.90)
        del strategy_context
        requested_symbols = max(self._safe_int(market_symbol_count, 0), 0)
        # A single shortlisted symbol still needs enough room for the
        # pre-analysis context work already spent in this round.  Reserving
        # only one symbol made the first candidate reach the model boundary
        # with less than its start reserve and produced a zero-analysis round.
        # Keep a two-symbol minimum so a sparse shortlist cannot starve the
        # market loop; this changes scheduling capacity only, never entry
        # permission or sizing.
        target_symbols = min(max(requested_symbols, 2), 8)
        per_symbol_floor = max(
            24.0,
            interval,
            self.market_symbol_minimum_start_budget_seconds()
            + MARKET_SYMBOL_SCHEDULER_OVERHEAD_SECONDS,
        )
        market_budget = (
            max(base_budget, target_symbols * per_symbol_floor)
            if requested_symbols > 0
            else base_budget
        )
        # The watchdog is a hard stuck-round kill switch, not a second market
        # scheduler budget. Coupling the two made a low legacy watchdog (for
        # example 55s) reduce a normal round to ~41s and defer every candidate
        # before model inference. Keep the soft market budget bounded only by
        # the scheduler contract; the watchdog itself is sized below to cover
        # this contract plus finalization.
        return min(market_budget, MARKET_ROUND_SCHEDULER_MAX_SECONDS)

    def market_symbol_minimum_start_budget_seconds(self) -> float:
        """Reserve context, viable inference, and persistence for one symbol."""

        return round(
            self.market_symbol_context_timeout_seconds()
            + MARKET_SYMBOL_ANALYSIS_MIN_SECONDS
            + MARKET_MODEL_COMPLETION_RESERVE_SECONDS,
            3,
        )

    def market_symbol_start_reserve_seconds(
        self,
        strategy_context: dict[str, Any] | None = None,
        market_symbol_count: int | None = None,
    ) -> float:
        """Return remaining time needed before starting another market AI symbol."""

        budget_seconds = self.market_round_time_budget_seconds(
            strategy_context=strategy_context,
            market_symbol_count=market_symbol_count,
        )
        return round(
            min(self.market_symbol_minimum_start_budget_seconds(), budget_seconds),
            3,
        )

    def market_symbol_analysis_timeout_seconds(
        self,
        *,
        remaining_round_seconds: float,
        remaining_symbol_count: int,
    ) -> float:
        """Return a model window that cannot overrun the market round budget.

        A started symbol still gets the normal provider window when the round
        has enough time. Near the round boundary it must inherit the remaining
        budget instead; otherwise one slow provider can run past the scheduler
        budget and delay every deferred symbol in the next round.
        """

        del remaining_symbol_count
        normal_timeout = self.market_model_inference_timeout_seconds()
        try:
            remaining = max(float(remaining_round_seconds or 0.0), 0.0)
        except (TypeError, ValueError):
            remaining = 0.0
        budget_limited_timeout = max(
            remaining - MARKET_MODEL_COMPLETION_RESERVE_SECONDS,
            0.0,
        )
        return round(min(normal_timeout, budget_limited_timeout), 3)

    @staticmethod
    def market_symbol_model_start_defer_reason(
        symbol_timeout_seconds: float,
    ) -> str | None:
        """Reject model work that cannot receive a viable expert window."""

        try:
            available_seconds = max(float(symbol_timeout_seconds or 0.0), 0.0)
        except (TypeError, ValueError):
            available_seconds = 0.0
        if available_seconds <= 0.0:
            return "time_budget_exhausted"
        if available_seconds < MARKET_SYMBOL_ANALYSIS_MIN_SECONDS:
            return "model_start_budget_insufficient"
        return None

    def market_symbol_context_timeout_seconds(self) -> float:
        """Return the independent deadline for memory and local context work."""

        settings.refresh_runtime_env()
        local_tools_timeout = max(
            float(settings.local_ai_tools_timeout_seconds or 0.0),
            0.0,
        )
        requested = (
            max(
                MARKET_MEMORY_CONTEXT_TIMEOUT_SECONDS,
                MARKET_LOCAL_ML_CONTEXT_ESTIMATE_SECONDS,
                local_tools_timeout + MARKET_LOCAL_AI_TOOLS_STAGE_GRACE_SECONDS,
            )
            + MARKET_CONTEXT_DEADLINE_RESERVE_SECONDS
        )
        return round(
            min(max(requested, 1.0), MARKET_SYMBOL_CONTEXT_MAX_SECONDS),
            3,
        )

    async def _market_independent_quant_contexts(
        self,
        *,
        symbol: str,
        fv: Any,
        open_positions: list[dict[str, Any]],
        context_deadline_monotonic: float,
        market_ai_deadline_monotonic: float,
        timings: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Fetch independent quant sources concurrently before combining them."""

        loop = asyncio.get_running_loop()
        started_monotonic = loop.time()
        remaining_context_seconds = max(
            context_deadline_monotonic - started_monotonic,
            0.0,
        )
        ml_lock_wait_seconds = min(
            MARKET_LOCAL_ML_QUEUE_TIMEOUT_SECONDS,
            max(
                remaining_context_seconds - MARKET_CONTEXT_DEADLINE_RESERVE_SECONDS,
                0.0,
            ),
        )
        remaining_round_context_seconds = max(
            market_ai_deadline_monotonic
            - started_monotonic
            - MARKET_MODEL_COMPLETION_RESERVE_SECONDS,
            0.0,
        )
        local_tools_timeout_seconds = min(
            max(float(settings.local_ai_tools_timeout_seconds or 0.0), 0.0),
            remaining_round_context_seconds,
        )
        local_tools_deadline_monotonic = min(
            context_deadline_monotonic,
            max(
                market_ai_deadline_monotonic - MARKET_MODEL_COMPLETION_RESERVE_SECONDS,
                started_monotonic,
            ),
        )

        # The Phase 3 quant API owns independent models and does not consume the
        # local ML payload. Both sources are combined after they finish, so a
        # slow local model cannot spend the remote inference budget first.
        memory_context, ml_signal_context, local_ai_tools_context = await asyncio.gather(
            self._bounded_market_context_value(
                "memory_vector_context",
                self._memory_context_with_vector_feedback(symbol),
                {
                    "memory_feedback": {
                        "status": "analysis_budget_deferred",
                        "production_permission": False,
                    }
                },
                deadline_monotonic=context_deadline_monotonic,
                timeout_seconds=MARKET_MEMORY_CONTEXT_TIMEOUT_SECONDS,
                timings=timings,
            ),
            self._market_local_ml_context_value(
                fv,
                lock_wait_seconds=ml_lock_wait_seconds,
                remaining_seconds_at_start=remaining_context_seconds,
                timings=timings,
            ),
            self._bounded_market_context_value(
                "local_ai_tools_context",
                self._local_ai_tools_context(
                    fv,
                    None,
                    open_positions=open_positions,
                    include_exit_advice=False,
                ),
                {
                    "enabled": bool(settings.local_ai_tools_enabled),
                    "status": "analysis_budget_deferred",
                    "production_permission": False,
                },
                deadline_monotonic=local_tools_deadline_monotonic,
                timeout_seconds=(
                    local_tools_timeout_seconds + MARKET_LOCAL_AI_TOOLS_STAGE_GRACE_SECONDS
                ),
                timings=timings,
                timeout_fallback={
                    "enabled": bool(settings.local_ai_tools_enabled),
                    "status": "timeout",
                    "reason": "local_ai_tools_context_timeout",
                    "production_permission": False,
                },
            ),
        )
        return memory_context, ml_signal_context, local_ai_tools_context

    def market_model_inference_timeout_seconds(self) -> float:
        """Return enough time for the configured expert execution strategy.

        The fixed expert slots share one local Qwen3.8-27B carrier. That route
        gets one batch request only; malformed or timed-out output fails closed
        instead of consuming an independent retry window.
        """

        settings.refresh_runtime_env()
        target_qwen_configured = self._target_qwen_single_call_route()
        independent_window = self._independent_expert_window_seconds()
        batch_window = 0.0
        if bool(settings.ai_batch_experts_enabled):
            batch_window = max(
                float(settings.ai_batch_expert_timeout_seconds or 0.0),
                MARKET_SYMBOL_ANALYSIS_MIN_SECONDS,
            )
            # The target topology has one local Qwen3.8-27B carrier.  The
            # generic 35-second batch setting is for cloud/multi-provider
            # callers and makes a stale response look like a healthy model
            # that is merely "slow". Keep the outer market budget aligned
            # with the complete bounded target call, including queue and
            # response delivery margin.
            if target_qwen_configured:
                batch_window = PHASE3_TARGET_CALLER_TIMEOUT_SECONDS
        if batch_window > 0.0:
            independent_window = 0.0
        decision_timeout = max(
            float(settings.ai_decision_maker_timeout_seconds or 0.0),
            0.0,
        )
        # The target batch uses deterministic cross-validation and skips a
        # second model consultation. Reserve only the completion window.
        cross_validation_timeout = (
            0.0 if target_qwen_configured else min(max(decision_timeout * 0.60, 6.0), 12.0)
        )
        return round(
            batch_window
            + independent_window
            + cross_validation_timeout
            + MARKET_MODEL_COMPLETION_RESERVE_SECONDS,
            3,
        )

    def market_symbol_total_budget_seconds(self) -> float:
        """Return the context plus model budget used for scheduling only."""

        return round(
            self.market_symbol_context_timeout_seconds()
            + self.market_model_inference_timeout_seconds(),
            3,
        )

    def position_loop_interval_seconds(self) -> float:
        """Return the sleep interval between independent position-review rounds."""

        settings.refresh_runtime_env()
        interval = max(10.0, float(settings.decision_interval_seconds or 60))
        # Position review owns private exchange reads and protective-order
        # reconciliation. Keep enough spacing to prevent overlapping rounds.
        return max(30.0, interval * 0.65)

    def market_loop_interval_seconds(self) -> float:
        """Return the sleep interval between independent market-scan rounds."""

        settings.refresh_runtime_env()
        interval = max(10.0, float(settings.decision_interval_seconds or 60))
        # Market scans fan out feature, model, and exchange work. A 30s floor
        # prevents an over-eager runtime value from creating catch-up loops.
        return max(30.0, min(60.0, interval * 0.35))

    def market_round_watchdog_seconds(self) -> float:
        """Return the hard watchdog for a genuinely stuck market-analysis round."""

        settings.refresh_runtime_env()
        expert_budget = (
            float(settings.ai_batch_expert_timeout_seconds or 0.0)
            + float(settings.ai_decision_maker_timeout_seconds or 0.0)
            + float(settings.local_ai_tools_timeout_seconds or 0.0)
        )
        configured_watchdog = float(settings.market_analysis_watchdog_seconds or 180)
        return min(
            max(
                configured_watchdog,
                expert_budget * 2.0,
                MARKET_ROUND_SCHEDULER_MAX_SECONDS + MARKET_ROUND_FINALIZATION_RESERVE_SECONDS,
            ),
            MARKET_ROUND_WATCHDOG_MAX_SECONDS,
        )

    def position_round_watchdog_seconds(self) -> float:
        """Return the stuck-round watchdog for one full position-review round.

        Position review also has softer per-stage deadlines.  The round watchdog
        must be larger than those stage budgets; otherwise a normal slow review
        gets cancelled before the stage code can skip one group and persist the
        real diagnostic.
        """

        settings.refresh_runtime_env()
        interval = max(10.0, float(settings.decision_interval_seconds or 60))
        stage_budget = self.position_review_stage_timeout_seconds()
        configured_watchdog = float(
            settings.position_analysis_watchdog_seconds
            or settings.market_analysis_watchdog_seconds
            or 180
        )
        return max(configured_watchdog, interval * 4.0, stage_budget * 2.0)

    def position_round_work_budget_seconds(self) -> float:
        """Leave enough time for a position round to finalize before its watchdog."""

        watchdog_seconds = self.position_round_watchdog_seconds()
        finalization_reserve = min(15.0, max(5.0, watchdog_seconds * 0.1))
        return max(1.0, watchdog_seconds - finalization_reserve)

    def round_start_reconcile_timeout_seconds(self) -> float:
        """Return the short OKX sync boundary used at analysis round start."""

        settings.refresh_runtime_env()
        interval = max(10.0, float(settings.decision_interval_seconds or 60))
        return max(14.0, min(20.0, interval * 0.5))

    def okx_authoritative_sync_interval_seconds(self) -> float:
        """Return the background cadence for current OKX position sync."""

        settings.refresh_runtime_env()
        interval = max(10.0, float(settings.decision_interval_seconds or 60))
        return max(20.0, min(60.0, interval * 0.5))

    def okx_authoritative_sync_timeout_seconds(self) -> float:
        """Allow the independent OKX sync loop to finish its full account pass."""

        settings.refresh_runtime_env()
        interval = max(10.0, float(settings.decision_interval_seconds or 60))
        return max(30.0, min(45.0, interval * 1.5))

    def okx_order_fact_sync_interval_seconds(self) -> float:
        """Return the normal cadence for optional OKX order-fact repair."""

        return max(90.0, self.okx_authoritative_sync_interval_seconds() * 4.0)

    def okx_order_fact_sync_degraded_interval_seconds(self) -> float:
        """Back off optional order-fact repair after OKX native fact timeouts."""

        return max(240.0, self.okx_authoritative_sync_interval_seconds() * 8.0)

    def okx_order_fact_discovery_interval_seconds(self) -> float:
        """Return the cadence for discovering exchange-created order ids.

        Attached TP/SL orders receive a new OKX ordId only after they trigger.
        Priority sync cannot know that id in advance, so account-wide discovery
        must run periodically even when every local order is already complete.
        """

        return max(180.0, self.okx_order_fact_sync_interval_seconds() * 2.0)

    def _okx_order_fact_account_discovery_due(
        self,
        now: datetime | None = None,
    ) -> bool:
        now = now or datetime.now(UTC)
        last_finished_at = getattr(
            self,
            "_okx_order_fact_discovery_last_finished_at",
            None,
        )
        last_attempt_at = getattr(
            self,
            "_okx_order_fact_discovery_last_attempt_at",
            None,
        )
        reference_at = max(
            (value for value in (last_finished_at, last_attempt_at) if isinstance(value, datetime)),
            default=None,
        )
        if reference_at is None:
            return True
        return (now - reference_at).total_seconds() >= (
            self.okx_order_fact_discovery_interval_seconds()
        )

    def okx_order_fact_sync_timeout_seconds(self) -> float:
        """Bound targeted background order-fact recovery."""

        return 60.0

    def okx_order_fact_discovery_timeout_seconds(self) -> float:
        """Allow account-wide discovery to finish under normal runtime DB contention."""

        return max(120.0, self.okx_order_fact_sync_timeout_seconds() * 2.0)

    def okx_settlement_fact_sync_interval_seconds(self) -> float:
        """Return the cadence for account-level OKX history mirror refresh."""

        return max(60.0, self.okx_authoritative_sync_interval_seconds() * 3.0)

    def okx_position_settlement_sync_interval_seconds(self) -> float:
        """Return the retry cadence for official closed-position settlement."""

        return 10.0

    def okx_lifecycle_fragment_repair_interval_seconds(self) -> float:
        """Return the cadence for bounded repair of historical OKX lifecycles."""

        return 300.0

    def _okx_authoritative_sync_status_payload(
        self,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Return runtime diagnostics for the current-position OKX sync loop."""

        now = now or datetime.now(UTC)
        interval_seconds = self.okx_authoritative_sync_interval_seconds()
        stale_after_seconds = max(interval_seconds * 3.0, 180.0)
        started_at = getattr(self, "_okx_authoritative_sync_started_at", None)
        last_success_at = getattr(self, "_okx_authoritative_sync_last_success_at", None)
        last_failure_at = getattr(self, "_okx_authoritative_sync_last_failure_at", None)
        task = getattr(self, "_okx_authoritative_sync_task", None)
        last_success_age_seconds = (
            max((now - last_success_at).total_seconds(), 0.0)
            if isinstance(last_success_at, datetime)
            else None
        )
        last_failure_age_seconds = (
            max((now - last_failure_at).total_seconds(), 0.0)
            if isinstance(last_failure_at, datetime)
            else None
        )
        fresh_success_available = (
            isinstance(last_success_age_seconds, (int, float))
            and last_success_age_seconds <= stale_after_seconds
        )
        failure_after_success = isinstance(last_failure_at, datetime) and (
            not isinstance(last_success_at, datetime) or last_failure_at > last_success_at
        )
        status = "pending"
        if failure_after_success:
            status = "degraded" if fresh_success_available else "warning"
        elif isinstance(last_success_at, datetime):
            status = (
                "stale"
                if last_success_age_seconds is not None
                and last_success_age_seconds > stale_after_seconds
                else "ok"
            )
        return {
            "enabled": True,
            "status": status,
            "task_running": bool(task is not None and not task.done()),
            "interval_seconds": round(interval_seconds, 3),
            "stale_after_seconds": round(stale_after_seconds, 3),
            "last_started_at": started_at.isoformat() if isinstance(started_at, datetime) else None,
            "last_success_at": (
                last_success_at.isoformat() if isinstance(last_success_at, datetime) else None
            ),
            "last_success_age_seconds": (
                round(last_success_age_seconds, 3) if last_success_age_seconds is not None else None
            ),
            "last_failure_at": (
                last_failure_at.isoformat() if isinstance(last_failure_at, datetime) else None
            ),
            "last_failure_age_seconds": (
                round(last_failure_age_seconds, 3) if last_failure_age_seconds is not None else None
            ),
            "fresh_success_available": bool(fresh_success_available),
            "last_failure_covered_by_fresh_success": bool(
                failure_after_success and fresh_success_available
            ),
            "last_error": getattr(self, "_okx_authoritative_sync_last_error", None),
            "last_duration_seconds": getattr(
                self,
                "_okx_authoritative_sync_last_duration_seconds",
                None,
            ),
            "last_result_count": getattr(
                self,
                "_okx_authoritative_sync_last_result_count",
                None,
            ),
            "last_result_kinds": dict(
                getattr(self, "_okx_authoritative_sync_last_result_kinds", {}) or {}
            ),
            "last_requires_attention_count": int(
                getattr(
                    self,
                    "_okx_authoritative_sync_last_requires_attention_count",
                    0,
                )
                or 0
            ),
            "last_degraded_count": int(
                getattr(self, "_okx_authoritative_sync_last_degraded_count", 0) or 0
            ),
            "last_samples": list(getattr(self, "_okx_authoritative_sync_last_samples", []) or []),
            "success_count": int(getattr(self, "_okx_authoritative_sync_success_count", 0) or 0),
            "failure_count": int(getattr(self, "_okx_authoritative_sync_failure_count", 0) or 0),
            "order_fact_sync": self._okx_order_fact_sync_status_payload(now),
            "settlement_fact_sync": self._okx_settlement_fact_sync_status_payload(now),
            "position_settlement_sync": self._okx_position_settlement_sync_status_payload(now),
            "okx_lifecycle_fragment_repair": (
                self._okx_lifecycle_fragment_repair_status_payload(now)
            ),
            "source": "okx_private_api_current_positions",
        }

    def _okx_settlement_fact_sync_status_payload(
        self,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Return diagnostics for the account-level OKX history mirror sync."""

        now = now or datetime.now(UTC)
        task = getattr(self, "_okx_settlement_fact_sync_task", None)
        started_at = getattr(self, "_okx_settlement_fact_sync_last_started_at", None)
        finished_at = getattr(self, "_okx_settlement_fact_sync_last_finished_at", None)
        last_row = getattr(self, "_okx_settlement_fact_sync_last_row", None)
        last_finished_age_seconds = (
            max((now - finished_at).total_seconds(), 0.0)
            if isinstance(finished_at, datetime)
            else None
        )
        interval_seconds = self.okx_settlement_fact_sync_interval_seconds()
        status = "pending"
        if task is not None and not task.done():
            status = "running"
        elif isinstance(last_row, dict):
            status = str(last_row.get("status") or "ok").lower() or "ok"
        elif getattr(self, "_okx_settlement_fact_sync_last_error", None):
            status = "degraded"
        return {
            "status": status,
            "task_running": bool(task is not None and not task.done()),
            "last_started_at": started_at.isoformat() if isinstance(started_at, datetime) else None,
            "last_finished_at": (
                finished_at.isoformat() if isinstance(finished_at, datetime) else None
            ),
            "last_finished_age_seconds": (
                round(last_finished_age_seconds, 3)
                if last_finished_age_seconds is not None
                else None
            ),
            "last_error": getattr(self, "_okx_settlement_fact_sync_last_error", None),
            "last_row": last_row,
            "success_count": int(getattr(self, "_okx_settlement_fact_sync_success_count", 0) or 0),
            "deferred_count": int(
                getattr(self, "_okx_settlement_fact_sync_deferred_count", 0) or 0
            ),
            "failure_count": int(getattr(self, "_okx_settlement_fact_sync_failure_count", 0) or 0),
            "interval_seconds": round(interval_seconds, 3),
            "authoritative_outcome_feedback": self._authoritative_outcome_feedback_status_payload(
                now
            ),
        }

    def _authoritative_outcome_feedback_status_payload(
        self,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Return diagnostics for the non-blocking reflection backfill."""

        now = now or datetime.now(UTC)
        task = getattr(self, "_authoritative_outcome_feedback_task", None)
        finished_at = getattr(self, "_authoritative_outcome_feedback_last_finished_at", None)
        age_seconds = (
            max((now - finished_at).total_seconds(), 0.0)
            if isinstance(finished_at, datetime)
            else None
        )
        last_result = getattr(self, "_authoritative_outcome_feedback_last_result", None)
        status = "pending"
        if task is not None and not task.done():
            status = "running"
        elif isinstance(last_result, dict):
            status = str(last_result.get("status") or "completed").lower()
        elif getattr(self, "_authoritative_outcome_feedback_last_error", None):
            status = "degraded"
        started_at = getattr(self, "_authoritative_outcome_feedback_last_started_at", None)
        return {
            "status": status,
            "task_running": bool(task is not None and not task.done()),
            "last_started_at": started_at.isoformat() if isinstance(started_at, datetime) else None,
            "last_finished_at": (
                finished_at.isoformat() if isinstance(finished_at, datetime) else None
            ),
            "last_finished_age_seconds": (
                round(age_seconds, 3) if age_seconds is not None else None
            ),
            "last_result": last_result,
            "last_error": getattr(self, "_authoritative_outcome_feedback_last_error", None),
            "scheduled_count": int(
                getattr(self, "_authoritative_outcome_feedback_scheduled_count", 0) or 0
            ),
            "coalesced_count": int(
                getattr(self, "_authoritative_outcome_feedback_coalesced_count", 0) or 0
            ),
        }

    def _okx_position_settlement_sync_status_payload(
        self,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Return diagnostics for the non-blocking OKX official settlement sync."""

        now = now or datetime.now(UTC)
        task = getattr(self, "_okx_position_settlement_sync_task", None)
        started_at = getattr(self, "_okx_position_settlement_sync_last_started_at", None)
        finished_at = getattr(self, "_okx_position_settlement_sync_last_finished_at", None)
        last_row = getattr(self, "_okx_position_settlement_sync_last_row", None)
        last_finished_age_seconds = (
            max((now - finished_at).total_seconds(), 0.0)
            if isinstance(finished_at, datetime)
            else None
        )
        status = "pending"
        if task is not None and not task.done():
            status = "running"
        elif isinstance(last_row, dict):
            status = str(last_row.get("status") or "ok").lower() or "ok"
        elif getattr(self, "_okx_position_settlement_sync_last_error", None):
            status = "degraded"
        return {
            "status": status,
            "task_running": bool(task is not None and not task.done()),
            "last_started_at": started_at.isoformat() if isinstance(started_at, datetime) else None,
            "last_finished_at": (
                finished_at.isoformat() if isinstance(finished_at, datetime) else None
            ),
            "last_finished_age_seconds": (
                round(last_finished_age_seconds, 3)
                if last_finished_age_seconds is not None
                else None
            ),
            "last_error": getattr(self, "_okx_position_settlement_sync_last_error", None),
            "last_row": last_row,
            "success_count": int(
                getattr(self, "_okx_position_settlement_sync_success_count", 0) or 0
            ),
            "failure_count": int(
                getattr(self, "_okx_position_settlement_sync_failure_count", 0) or 0
            ),
            "retry_interval_seconds": round(
                self.okx_position_settlement_sync_interval_seconds(),
                3,
            ),
        }

    def _okx_lifecycle_fragment_repair_status_payload(
        self,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Return diagnostics for the separately scheduled lifecycle repair."""

        now = now or datetime.now(UTC)
        task = getattr(self, "_okx_lifecycle_fragment_repair_task", None)
        started_at = getattr(
            self,
            "_okx_lifecycle_fragment_repair_last_started_at",
            None,
        )
        finished_at = getattr(
            self,
            "_okx_lifecycle_fragment_repair_last_finished_at",
            None,
        )
        last_row = getattr(self, "_okx_lifecycle_fragment_repair_last_row", None)
        if task is not None and not task.done():
            status = "running"
        elif isinstance(last_row, dict):
            status = str(last_row.get("status") or "ok").lower() or "ok"
        elif getattr(self, "_okx_lifecycle_fragment_repair_last_error", None):
            status = "degraded"
        else:
            status = "pending"
        age_seconds = (
            max((now - finished_at).total_seconds(), 0.0)
            if isinstance(finished_at, datetime)
            else None
        )
        return {
            "status": status,
            "task_running": bool(task is not None and not task.done()),
            "last_started_at": (
                started_at.isoformat() if isinstance(started_at, datetime) else None
            ),
            "last_finished_at": (
                finished_at.isoformat() if isinstance(finished_at, datetime) else None
            ),
            "last_finished_age_seconds": (
                round(age_seconds, 3) if age_seconds is not None else None
            ),
            "last_error": getattr(
                self,
                "_okx_lifecycle_fragment_repair_last_error",
                None,
            ),
            "last_row": last_row,
            "success_count": int(
                getattr(self, "_okx_lifecycle_fragment_repair_success_count", 0) or 0
            ),
            "failure_count": int(
                getattr(self, "_okx_lifecycle_fragment_repair_failure_count", 0) or 0
            ),
            "interval_seconds": round(
                self.okx_lifecycle_fragment_repair_interval_seconds(),
                3,
            ),
        }

    def _okx_order_fact_sync_status_payload(
        self,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Return diagnostics for the non-blocking OKX order-fact sync."""

        now = now or datetime.now(UTC)
        task = getattr(self, "_okx_order_fact_sync_task", None)
        started_at = getattr(self, "_okx_order_fact_sync_last_started_at", None)
        finished_at = getattr(self, "_okx_order_fact_sync_last_finished_at", None)
        discovery_finished_at = getattr(
            self,
            "_okx_order_fact_discovery_last_finished_at",
            None,
        )
        discovery_attempt_at = getattr(
            self,
            "_okx_order_fact_discovery_last_attempt_at",
            None,
        )
        last_row = getattr(self, "_okx_order_fact_sync_last_row", None)
        last_finished_age_seconds = (
            max((now - finished_at).total_seconds(), 0.0)
            if isinstance(finished_at, datetime)
            else None
        )
        discovery_age_seconds = (
            max((now - discovery_finished_at).total_seconds(), 0.0)
            if isinstance(discovery_finished_at, datetime)
            else None
        )
        status = "pending"
        if task is not None and not task.done():
            status = "running"
        elif isinstance(last_row, dict):
            status = str(last_row.get("status") or "ok").lower() or "ok"
        elif getattr(self, "_okx_order_fact_sync_last_error", None):
            status = "degraded"
        sync_scope = (
            str(last_row.get("sync_scope") or "").strip() or None
            if isinstance(last_row, dict)
            else None
        )
        return {
            "status": status,
            "sync_scope": sync_scope,
            "task_running": bool(task is not None and not task.done()),
            "force_pending": bool(getattr(self, "_okx_order_fact_sync_force_pending", False)),
            "last_started_at": started_at.isoformat() if isinstance(started_at, datetime) else None,
            "last_finished_at": (
                finished_at.isoformat() if isinstance(finished_at, datetime) else None
            ),
            "last_finished_age_seconds": (
                round(last_finished_age_seconds, 3)
                if last_finished_age_seconds is not None
                else None
            ),
            "account_discovery_last_finished_at": (
                discovery_finished_at.isoformat()
                if isinstance(discovery_finished_at, datetime)
                else None
            ),
            "account_discovery_last_attempt_at": (
                discovery_attempt_at.isoformat()
                if isinstance(discovery_attempt_at, datetime)
                else None
            ),
            "account_discovery_age_seconds": (
                round(discovery_age_seconds, 3) if discovery_age_seconds is not None else None
            ),
            "account_discovery_interval_seconds": round(
                self.okx_order_fact_discovery_interval_seconds(),
                3,
            ),
            "last_error": getattr(self, "_okx_order_fact_sync_last_error", None),
            "success_count": int(getattr(self, "_okx_order_fact_sync_success_count", 0) or 0),
            "failure_count": int(getattr(self, "_okx_order_fact_sync_failure_count", 0) or 0),
            "timeout_seconds": round(self.okx_order_fact_sync_timeout_seconds(), 3),
            "account_discovery_timeout_seconds": round(
                self.okx_order_fact_discovery_timeout_seconds(),
                3,
            ),
            "normal_interval_seconds": round(self.okx_order_fact_sync_interval_seconds(), 3),
            "degraded_interval_seconds": round(
                self.okx_order_fact_sync_degraded_interval_seconds(),
                3,
            ),
        }

    def _okx_authoritative_sync_entry_block_reason(
        self,
        now: datetime | None = None,
    ) -> str | None:
        """Block new entries when OKX/local current-state truth is not healthy."""

        payload = self._okx_authoritative_sync_status_payload(now)
        status = str(payload.get("status") or "").lower()
        requires_attention = int(payload.get("last_requires_attention_count") or 0)
        last_error = str(payload.get("last_error") or "").strip()
        degraded_with_fresh_success = bool(
            status == "degraded"
            and payload.get("fresh_success_available") is True
            and payload.get("last_failure_covered_by_fresh_success") is True
        )
        if status != "ok" and not degraded_with_fresh_success:
            reason = {
                "pending": "OKX 自动对账尚未完成首次成功同步",
                "degraded": "OKX 自动对账处于降级状态",
                "warning": "OKX 自动对账异常",
                "stale": "OKX 自动对账已过期",
            }.get(status, "OKX 自动对账状态不可用")
            if last_error:
                reason = f"{reason}：{last_error}"
            return f"{reason}；暂停新开仓，等待 OKX 与本地后台状态恢复一致。"
        if requires_attention > 0:
            detail = self._okx_authoritative_sync_attention_detail(
                payload.get("last_samples"),
            )
            detail_text = f" 具体差异：{detail}；" if detail else ""
            return (
                f"OKX 自动对账发现 {requires_attention} 个当前状态差异需要复核；"
                f"{detail_text}暂停新开仓，等待状态对齐后再恢复。"
            )
        return None

    @staticmethod
    def _market_analysis_pause_reason(
        entry_pause_reason: str | None,
        *,
        run_market_analysis: bool,
    ) -> str | None:
        """Return only a true market-data pause, never an execution pause.

        Entry safety (account mode, OKX reconciliation, balance, and risk
        state) is enforced again at the final submit boundary.  Reusing that
        state to stop market observation creates a feedback loop: losses pause
        entries, paused entries stop training data, and the model never gets
        new evidence to recover.  Market analysis therefore continues whenever
        the caller requested it; the original reason remains available through
        ``entry_pause_reason`` for execution diagnostics.
        """

        if run_market_analysis:
            return None
        return entry_pause_reason

    @staticmethod
    def _okx_authoritative_sync_attention_detail(samples: Any) -> str | None:
        """Format the attention sample that made OKX/local current state unsafe."""

        if not isinstance(samples, list):
            return None
        details: list[str] = []
        for sample in samples:
            if not isinstance(sample, dict) or sample.get("requires_attention") is not True:
                continue
            kind = str(sample.get("kind") or "unknown").strip() or "unknown"
            pieces = [kind]
            symbol = str(sample.get("symbol") or "").strip()
            side = str(sample.get("side") or "").strip()
            exchange_order_id = str(sample.get("exchange_order_id") or "").strip()
            note = safe_error_text(sample.get("note"), limit=160) if sample.get("note") else None
            error = safe_error_text(sample.get("error"), limit=120) if sample.get("error") else None
            if symbol:
                pieces.append(symbol)
            if side:
                pieces.append(side)
            if exchange_order_id:
                pieces.append(f"订单 {exchange_order_id}")
            if note:
                pieces.append(note)
            if error:
                pieces.append(f"错误：{error}")
            details.append(" / ".join(pieces))
            if len(details) >= 3:
                break
        return "；".join(details) if details else None

    @staticmethod
    def _okx_authoritative_sync_result_summary(
        result: Any,
        *,
        sample_limit: int = 8,
    ) -> dict[str, Any]:
        """Summarize one OKX sync result without exposing large raw payloads."""

        rows = result if isinstance(result, list) else []
        kind_counts: Counter[str] = Counter()
        samples: list[dict[str, Any]] = []
        requires_attention_count = 0
        degraded_count = 0
        for row in rows:
            if not isinstance(row, dict):
                kind_counts["unknown"] += 1
                continue
            kind = str(row.get("kind") or "legacy_reconciled").strip() or "legacy_reconciled"
            kind_counts[kind] += 1
            if row.get("requires_attention") is True:
                requires_attention_count += 1
            if row.get("degraded") is True:
                degraded_count += 1
            if len(samples) >= sample_limit:
                continue
            samples.append(
                {
                    "kind": kind,
                    "symbol": row.get("symbol"),
                    "side": row.get("side"),
                    "exchange_order_id": row.get("exchange_order_id"),
                    "requires_attention": bool(row.get("requires_attention") is True),
                    "degraded": bool(row.get("degraded") is True),
                    "status": row.get("status"),
                    "okx_pull_available": row.get("okx_pull_available"),
                    "error": (
                        safe_error_text(row.get("error"), limit=180)
                        if row.get("error") is not None
                        else None
                    ),
                    "note": (
                        safe_error_text(row.get("note"), limit=180)
                        if row.get("note") is not None
                        else None
                    ),
                }
            )
        return {
            "count": len(rows),
            "kinds": dict(kind_counts),
            "requires_attention_count": requires_attention_count,
            "degraded_count": degraded_count,
            "samples": samples,
        }

    async def _sync_okx_order_facts_for_loop(self) -> dict[str, Any]:
        factory = getattr(self, "okx_order_fact_sync_factory", None)
        if factory is None:
            return {
                "kind": "order_fact_sync",
                "requires_attention": False,
                "note": "OKX order fact sync factory is not configured in this test runtime",
                "order_fact_sync": {"status": "skipped", "reason": "factory_not_configured"},
            }
        mode = "live" if mode_manager.mode.value == "live" else "paper"
        account_discovery = self._okx_order_fact_account_discovery_due()
        if account_discovery:
            self._okx_order_fact_discovery_last_attempt_at = datetime.now(UTC)
        timeout_seconds = (
            self.okx_order_fact_discovery_timeout_seconds()
            if account_discovery
            else self.okx_order_fact_sync_timeout_seconds()
        )
        isolated_runner = getattr(
            self,
            "_okx_order_fact_sync_isolated_runner",
            None,
        )
        if account_discovery and isolated_runner is not None:
            report = await isolated_runner(
                mode=mode,
                lookback_hours=24,
                limit=100,
                timeout_seconds=timeout_seconds,
            )
        else:
            report = await factory(
                mode=mode,
                lookback_hours=24,
                limit=100,
                priority_only=not account_discovery,
                timeout_seconds=timeout_seconds,
            ).sync()
        report = dict(report if isinstance(report, dict) else {})
        report["sync_scope"] = "account_discovery" if account_discovery else "priority"
        status = str(report.get("status") or "unknown").lower()
        unverified_count = int(report.get("unverified_count") or 0)
        okx_pull_available = bool(report.get("okx_pull_available") is not False)
        local_checked = int(report.get("local_checked") or 0)
        pull_error = (
            safe_error_text(report.get("error"), limit=180) if report.get("error") else None
        )
        if account_discovery and okx_pull_available and status in {"ok", "warning", "deferred"}:
            self._okx_order_fact_discovery_last_finished_at = datetime.now(UTC)
        degraded = not okx_pull_available
        requires_attention = unverified_count > 0 or (
            okx_pull_available and status in {"critical", "error", "unavailable"}
        )
        if degraded:
            note = (
                "OKX 订单事实同步降级：本轮未能从 OKX 拉取原生订单/成交数据，"
                f"status={status}, local_checked={local_checked}, "
                f"confirmed={int(report.get('confirmed_count') or 0)}, "
                f"unverified={unverified_count}"
            )
            if pull_error:
                note = f"{note}, error={pull_error}"
            note = f"{note}；当前持仓对账已单独执行，本轮不把拉取失败误判为当前状态差异。"
        elif requires_attention:
            note = (
                "OKX 订单事实同步发现本地已成交订单未被 OKX 原生成交确认："
                f"status={status}, local_checked={local_checked}, "
                f"confirmed={int(report.get('confirmed_count') or 0)}, "
                f"unverified={unverified_count}；需要复核后再允许新开仓。"
            )
        else:
            note = (
                f"OKX 订单事实同步正常：status={status}, "
                f"local_checked={local_checked}, "
                f"confirmed={int(report.get('confirmed_count') or 0)}, "
                f"unverified={unverified_count}, "
                f"backfilled={int(report.get('backfilled_count') or 0)}, "
                f"deferred_stages={len(report.get('deferred_stages') or [])}"
            )
        return {
            "kind": "order_fact_sync",
            "symbol": None,
            "side": None,
            "exchange_order_id": None,
            "requires_attention": requires_attention,
            "degraded": degraded,
            "status": status,
            "okx_pull_available": okx_pull_available,
            "error": pull_error,
            "note": note,
            "sync_scope": report["sync_scope"],
            "order_fact_sync": report,
        }

    async def _run_okx_order_fact_sync_subprocess(
        self,
        *,
        mode: str,
        lookback_hours: int,
        limit: int,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_okx_order_fact_sync.py"),
            "--mode",
            str(mode),
            "--lookback-hours",
            str(int(lookback_hours)),
            "--limit",
            str(int(limit)),
            "--timeout-seconds",
            str(float(timeout_seconds)),
        ]
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(PROJECT_ROOT),
                env=os.environ.copy(),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {
                "status": "deferred",
                "okx_pull_available": False,
                "error": safe_error_text(exc, limit=180),
                "deferred_stages": ["isolated_process"],
                "process_isolated": True,
            }
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=(float(timeout_seconds) + OKX_ORDER_FACT_SYNC_PROCESS_GRACE_SECONDS),
            )
        except asyncio.CancelledError:
            if process.returncode is None:
                process.kill()
                await process.wait()
            raise
        except TimeoutError:
            if process.returncode is None:
                process.kill()
                await process.wait()
            return {
                "status": "deferred",
                "okx_pull_available": False,
                "error": "isolated OKX order fact sync exceeded its process deadline",
                "deferred_stages": ["isolated_process"],
                "process_isolated": True,
            }

        try:
            stdout_text = stdout.decode("utf-8")
            result_frame = next(
                (
                    line.removeprefix(OKX_ORDER_FACT_SYNC_RESULT_PREFIX)
                    for line in reversed(stdout_text.splitlines())
                    if line.startswith(OKX_ORDER_FACT_SYNC_RESULT_PREFIX)
                ),
                None,
            )
            if result_frame is None:
                raise ValueError("OKX order fact sync result frame missing")
            payload = json.loads(result_frame)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            stderr_text = stderr.decode("utf-8", errors="replace").strip()
            return {
                "status": "deferred",
                "okx_pull_available": False,
                "error": (
                    safe_error_tail(stderr_text, limit=500, fallback="")
                    or safe_error_tail(exc, limit=500)
                ),
                "deferred_stages": ["isolated_process"],
                "process_isolated": True,
            }
        report = (
            dict(payload)
            if isinstance(payload, dict)
            else {
                "status": "deferred",
                "okx_pull_available": False,
                "error": "isolated OKX order fact sync response was not an object",
                "deferred_stages": ["isolated_process"],
            }
        )
        if process.returncode != 0 and str(report.get("status") or "") != "deferred":
            report.update(
                {
                    "status": "deferred",
                    "okx_pull_available": False,
                    "error": safe_error_tail(
                        stderr.decode("utf-8", errors="replace"),
                        limit=500,
                        fallback=(
                            "isolated OKX order fact sync exited with code "
                            f"{process.returncode} without stderr"
                        ),
                    ),
                    "deferred_stages": ["isolated_process"],
                }
            )
        report["process_isolated"] = True
        return report

    def request_okx_order_fact_recovery(self, _execution_mode: str) -> None:
        """Force authoritative fill sync after any exchange-confirmed execution."""

        self._start_okx_order_fact_sync_background(force=True)

    def _start_okx_order_fact_sync_background(self, *, force: bool = False) -> None:
        """Start optional OKX order-fact sync without delaying current-position sync."""

        if getattr(self, "okx_order_fact_sync_factory", None) is None:
            return
        task = getattr(self, "_okx_order_fact_sync_task", None)
        if task is not None and not task.done():
            if force:
                self._okx_order_fact_sync_force_pending = True
            return
        now = datetime.now(UTC)
        last_finished_at = getattr(self, "_okx_order_fact_sync_last_finished_at", None)
        if not force and isinstance(last_finished_at, datetime):
            last_row = getattr(self, "_okx_order_fact_sync_last_row", None)
            degraded = bool(
                isinstance(last_row, dict)
                and (
                    last_row.get("degraded") is True
                    or last_row.get("okx_pull_available") is False
                    or str(last_row.get("status") or "").lower() in {"warning", "error", "critical"}
                )
            )
            min_interval = (
                self.okx_order_fact_sync_degraded_interval_seconds()
                if degraded
                else self.okx_order_fact_sync_interval_seconds()
            )
            if (now - last_finished_at).total_seconds() < min_interval:
                return
        self._okx_order_fact_sync_last_started_at = now
        if force:
            self._okx_order_fact_sync_force_pending = False
        task = asyncio.create_task(self._sync_okx_order_facts_for_loop())
        self._okx_order_fact_sync_task = task
        task.add_done_callback(self._consume_okx_order_fact_sync_result)

    def _consume_okx_order_fact_sync_result(self, task: asyncio.Task) -> None:
        """Persist optional order-fact sync outcome as diagnostics only."""

        if task.cancelled():
            return
        finished_at = datetime.now(UTC)
        self._okx_order_fact_sync_last_finished_at = finished_at
        try:
            row = task.result()
        except Exception as exc:
            error = safe_error_text(exc, limit=180)
            self._okx_order_fact_sync_last_error = error
            self._okx_order_fact_sync_failure_count = (
                int(getattr(self, "_okx_order_fact_sync_failure_count", 0) or 0) + 1
            )
            self._okx_order_fact_sync_last_row = {
                "kind": "order_fact_sync",
                "symbol": None,
                "side": None,
                "exchange_order_id": None,
                "requires_attention": False,
                "degraded": True,
                "status": "degraded",
                "okx_pull_available": False,
                "error": error,
                "note": (
                    "OKX 订单事实后台同步降级：本轮未能拉取原生订单/成交数据；"
                    "当前持仓对账已独立完成，本次降级不作为当前状态差异阻断新开仓。"
                ),
            }
        else:
            self._okx_order_fact_sync_last_error = None
            self._okx_order_fact_sync_success_count = (
                int(getattr(self, "_okx_order_fact_sync_success_count", 0) or 0) + 1
            )
            self._okx_order_fact_sync_last_row = (
                row
                if isinstance(row, dict)
                else {
                    "kind": "order_fact_sync",
                    "requires_attention": False,
                    "degraded": True,
                    "status": "degraded",
                    "okx_pull_available": False,
                    "error": "invalid_order_fact_sync_result",
                    "note": "OKX 订单事实后台同步返回了无效结果；当前持仓对账不受影响。",
                }
            )
        if getattr(self, "_okx_order_fact_sync_task", None) is task:
            self._okx_order_fact_sync_task = None
        if bool(getattr(self, "_okx_order_fact_sync_force_pending", False)):
            self._okx_order_fact_sync_force_pending = False
            self._start_okx_order_fact_sync_background(force=True)

    async def _okx_settlement_fact_sync_loop(self) -> None:
        """Keep authoritative OKX settlement facts current account-wide."""

        while self._running:
            factory = getattr(self, "okx_settlement_fact_sync_factory", None)
            if factory is None:
                await asyncio.sleep(self.okx_settlement_fact_sync_interval_seconds())
                continue
            started_at = datetime.now(UTC)
            self._okx_settlement_fact_sync_last_started_at = started_at
            try:
                mode = "live" if mode_manager.mode.value == "live" else "paper"
                row = await factory(
                    mode=mode,
                    lookback_hours=72,
                    limit=100,
                    max_pages=5,
                    timeout_seconds=12.0,
                ).sync_once()
                if not isinstance(row, dict):
                    row = {
                        "status": "degraded",
                        "mode": mode,
                        "source": "okx_settlement_fact_mirror",
                        "okx_pull_available": False,
                        "error": "invalid_settlement_fact_sync_result",
                    }
                self._okx_settlement_fact_sync_last_row = row
                error = safe_error_text(row.get("error"), limit=220) if row.get("error") else None
                self._okx_settlement_fact_sync_last_error = error
                status = str(row.get("status") or "").lower()
                if status == "ok":
                    self._okx_settlement_fact_sync_success_count = (
                        int(
                            getattr(
                                self,
                                "_okx_settlement_fact_sync_success_count",
                                0,
                            )
                            or 0
                        )
                        + 1
                    )
                elif status == "deferred":
                    self._okx_settlement_fact_sync_deferred_count = (
                        int(
                            getattr(
                                self,
                                "_okx_settlement_fact_sync_deferred_count",
                                0,
                            )
                            or 0
                        )
                        + 1
                    )
                else:
                    self._okx_settlement_fact_sync_failure_count = (
                        int(
                            getattr(
                                self,
                                "_okx_settlement_fact_sync_failure_count",
                                0,
                            )
                            or 0
                        )
                        + 1
                    )
                if status not in {"degraded", "error", "critical"}:
                    changed_count = int(row.get("position_history_inserted_count") or 0) + int(
                        row.get("position_history_updated_count") or 0
                    )
                    if changed_count > 0:
                        row["authoritative_outcome_feedback"] = (
                            self._schedule_authoritative_outcome_feedback(
                                mode,
                                changed_count=changed_count,
                            )
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error = safe_error_text(exc, limit=220)
                self._okx_settlement_fact_sync_last_error = error
                self._okx_settlement_fact_sync_last_row = {
                    "status": "degraded",
                    "mode": mode_manager.mode.value,
                    "source": "okx_settlement_fact_mirror",
                    "okx_pull_available": False,
                    "position_history_count": 0,
                    "account_bill_count": 0,
                    "error": error,
                }
                self._okx_settlement_fact_sync_failure_count = (
                    int(getattr(self, "_okx_settlement_fact_sync_failure_count", 0) or 0) + 1
                )
                logger.warning(
                    "OKX settlement fact background sync failed",
                    error=error,
                )
            finally:
                self._okx_settlement_fact_sync_last_finished_at = datetime.now(UTC)
            await asyncio.sleep(self.okx_settlement_fact_sync_interval_seconds())

    def _schedule_authoritative_outcome_feedback(
        self,
        mode: str,
        *,
        changed_count: int,
    ) -> dict[str, Any]:
        """Schedule reflection backfill without blocking settlement synchronization."""

        task = getattr(self, "_authoritative_outcome_feedback_task", None)
        if task is not None and not task.done():
            self._authoritative_outcome_feedback_coalesced_count = (
                int(getattr(self, "_authoritative_outcome_feedback_coalesced_count", 0) or 0) + 1
            )
            return {
                "status": "queued",
                "reason": "feedback_in_progress",
                "changed_count": int(changed_count or 0),
            }

        started_at = datetime.now(UTC)
        self._authoritative_outcome_feedback_last_started_at = started_at
        self._authoritative_outcome_feedback_last_error = None
        self._authoritative_outcome_feedback_scheduled_count = (
            int(getattr(self, "_authoritative_outcome_feedback_scheduled_count", 0) or 0) + 1
        )

        async def run() -> None:
            last_result: dict[str, Any] | None = None
            try:
                for attempt in range(1, AUTHORITATIVE_OUTCOME_FEEDBACK_MAX_ATTEMPTS + 1):
                    try:
                        result = await asyncio.wait_for(
                            self.expert_memory_service.backfill_trade_reflections(mode),
                            timeout=AUTHORITATIVE_OUTCOME_FEEDBACK_TIMEOUT_SECONDS,
                        )
                        last_result = (
                            dict(result) if isinstance(result, dict) else {"status": "completed"}
                        )
                        if last_result.get("status") == "completed":
                            self._authoritative_outcome_feedback_last_result = last_result
                            self._authoritative_outcome_feedback_last_error = None
                            return
                    except TimeoutError:
                        last_result = {
                            "status": "deferred",
                            "reason": "feedback_timeout",
                            "attempt": attempt,
                            "max_attempts": AUTHORITATIVE_OUTCOME_FEEDBACK_MAX_ATTEMPTS,
                        }
                        self._authoritative_outcome_feedback_last_error = "feedback_timeout"
                        logger.warning(
                            "authoritative outcome feedback timed out in background",
                            mode=mode,
                            attempt=attempt,
                            max_attempts=AUTHORITATIVE_OUTCOME_FEEDBACK_MAX_ATTEMPTS,
                        )
                    except Exception as exc:
                        error = safe_error_text(exc, limit=180)
                        last_result = {
                            "status": "degraded",
                            "error": error,
                            "attempt": attempt,
                            "max_attempts": AUTHORITATIVE_OUTCOME_FEEDBACK_MAX_ATTEMPTS,
                        }
                        self._authoritative_outcome_feedback_last_error = error
                        logger.warning(
                            "authoritative outcome feedback failed in background",
                            mode=mode,
                            attempt=attempt,
                            max_attempts=AUTHORITATIVE_OUTCOME_FEEDBACK_MAX_ATTEMPTS,
                            error=error,
                        )

                    if attempt < AUTHORITATIVE_OUTCOME_FEEDBACK_MAX_ATTEMPTS:
                        await asyncio.sleep(AUTHORITATIVE_OUTCOME_FEEDBACK_RETRY_DELAY_SECONDS)

                self._authoritative_outcome_feedback_last_result = last_result or {
                    "status": "degraded",
                    "reason": "feedback_no_result",
                }
            except asyncio.CancelledError:
                raise
            finally:
                self._authoritative_outcome_feedback_last_finished_at = datetime.now(UTC)

        task = asyncio.create_task(run())
        self._authoritative_outcome_feedback_task = task

        def finish(finished: asyncio.Task) -> None:
            if getattr(self, "_authoritative_outcome_feedback_task", None) is finished:
                self._authoritative_outcome_feedback_task = None

        task.add_done_callback(finish)
        return {
            "status": "scheduled",
            "changed_count": int(changed_count or 0),
        }

    async def _okx_position_settlement_sync_loop(self) -> None:
        """Retry official OKX settlement for recently closed local positions."""

        while self._running:
            factory = getattr(self, "okx_position_settlement_sync_factory", None)
            if factory is None:
                await asyncio.sleep(self.okx_position_settlement_sync_interval_seconds())
                continue
            started_at = datetime.now(UTC)
            self._okx_position_settlement_sync_last_started_at = started_at
            try:
                mode = "live" if mode_manager.mode.value == "live" else "paper"
                row = await factory(
                    mode=mode,
                    retry_seconds=self.okx_position_settlement_sync_interval_seconds(),
                    limit=10,
                ).sync_once(include_lifecycle_fragment_repair=False)
                self._okx_position_settlement_sync_last_row = row
                self._okx_position_settlement_sync_last_error = None
                self._okx_position_settlement_sync_success_count = (
                    int(getattr(self, "_okx_position_settlement_sync_success_count", 0) or 0) + 1
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error = safe_error_text(exc, limit=220)
                self._okx_position_settlement_sync_last_error = error
                self._okx_position_settlement_sync_last_row = {
                    "status": "degraded",
                    "mode": mode_manager.mode.value,
                    "error": error,
                    "checked_count": 0,
                    "reconciled_count": 0,
                    "decision_outcome_count": 0,
                    "exception_count": 0,
                    "skipped_count": 0,
                    "samples": [],
                }
                self._okx_position_settlement_sync_failure_count = (
                    int(getattr(self, "_okx_position_settlement_sync_failure_count", 0) or 0) + 1
                )
                logger.warning(
                    "OKX position settlement background sync failed",
                    error=error,
                )
            finally:
                self._okx_position_settlement_sync_last_finished_at = datetime.now(UTC)
            await asyncio.sleep(self.okx_position_settlement_sync_interval_seconds())

    async def _okx_lifecycle_fragment_repair_loop(self) -> None:
        """Repair missing local fragments without delaying settlement retries."""

        interval = self.okx_lifecycle_fragment_repair_interval_seconds()
        while self._running:
            factory = getattr(self, "okx_position_settlement_sync_factory", None)
            if factory is None:
                await asyncio.sleep(interval)
                continue
            started_at = datetime.now(UTC)
            self._okx_lifecycle_fragment_repair_last_started_at = started_at
            try:
                mode = "live" if mode_manager.mode.value == "live" else "paper"
                row = await factory(
                    mode=mode,
                ).repair_missing_lifecycle_fragments_once()
                self._okx_lifecycle_fragment_repair_last_row = row
                self._okx_lifecycle_fragment_repair_last_error = None
                self._okx_lifecycle_fragment_repair_success_count = (
                    int(
                        getattr(
                            self,
                            "_okx_lifecycle_fragment_repair_success_count",
                            0,
                        )
                        or 0
                    )
                    + 1
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error = safe_error_text(exc, limit=220)
                self._okx_lifecycle_fragment_repair_last_error = error
                self._okx_lifecycle_fragment_repair_last_row = {
                    "status": "degraded",
                    "mode": mode_manager.mode.value,
                    "error": error,
                    "created_count": 0,
                    "samples": [],
                }
                self._okx_lifecycle_fragment_repair_failure_count = (
                    int(
                        getattr(
                            self,
                            "_okx_lifecycle_fragment_repair_failure_count",
                            0,
                        )
                        or 0
                    )
                    + 1
                )
                logger.warning(
                    "OKX lifecycle fragment repair failed",
                    error=error,
                )
            finally:
                self._okx_lifecycle_fragment_repair_last_finished_at = datetime.now(UTC)
            await asyncio.sleep(interval)

    async def _run_shadow_backtest_update(self, *, limit: int) -> int:
        self._shadow_backtest_update_last_started_at = datetime.now(UTC)
        # Native labels expire after one minute. Recovery must not consume
        # that collection window before due samples have captured their exit.
        completed = await asyncio.wait_for(
            self.shadow_backtest_service.update_due(limit=limit),
            timeout=SHADOW_BACKTEST_UPDATE_TIMEOUT_SECONDS,
        )
        recover = getattr(self.shadow_backtest_service, "recover_missing_market_samples", None)
        now = datetime.now(UTC)
        next_allowed = getattr(self, "_market_shadow_sample_recovery_next_allowed_at", None)
        recovery_due = not isinstance(next_allowed, datetime) or now >= next_allowed
        if callable(recover) and recovery_due:
            self._market_shadow_sample_recovery_last_started_at = now
            self._market_shadow_sample_recovery_next_allowed_at = now + timedelta(
                seconds=SHADOW_BACKTEST_MARKET_RECOVERY_INTERVAL_SECONDS
            )
            try:
                recovery = await asyncio.wait_for(
                    recover(
                        lookback_minutes=SHADOW_BACKTEST_MARKET_RECOVERY_LOOKBACK_MINUTES,
                        limit=SHADOW_BACKTEST_MARKET_RECOVERY_LIMIT,
                    ),
                    timeout=SHADOW_BACKTEST_RECOVERY_TIMEOUT_SECONDS,
                )
            except Exception as exc:
                recovery = {
                    "scanned": 0,
                    "recovered": 0,
                    "failed": 1,
                    "error": safe_error_text(exc, limit=180),
                }
                logger.error("shadow sample recovery scan failed", error=recovery["error"])
            recovery["scheduled_interval_seconds"] = (
                SHADOW_BACKTEST_MARKET_RECOVERY_INTERVAL_SECONDS
            )
            recovery["scan_limit"] = SHADOW_BACKTEST_MARKET_RECOVERY_LIMIT
            recovery["throttled"] = False
            self._market_shadow_sample_recovery_last_result = recovery
        elif callable(recover):
            self._market_shadow_sample_recovery_throttled_count = (
                int(getattr(self, "_market_shadow_sample_recovery_throttled_count", 0) or 0) + 1
            )
            self._market_shadow_sample_recovery_last_result = {
                "scanned": 0,
                "recovered": 0,
                "failed": 0,
                "throttled": True,
                "next_allowed_at": (
                    next_allowed.isoformat() if isinstance(next_allowed, datetime) else None
                ),
                "scheduled_interval_seconds": SHADOW_BACKTEST_MARKET_RECOVERY_INTERVAL_SECONDS,
                "scan_limit": SHADOW_BACKTEST_MARKET_RECOVERY_LIMIT,
            }
        return completed

    async def _shadow_backtest_maintenance_loop(self) -> None:
        """Collect maturing labels even while a market analysis round is busy."""

        while self._running:
            try:
                await self._update_shadow_backtests_for_round(
                    analysis_scope="market",
                    results={},
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception(
                    "shadow maintenance scheduler failed",
                    error=safe_error_text(exc),
                )
            await asyncio.sleep(SHADOW_BACKTEST_MARKET_UPDATE_INTERVAL_SECONDS)

    def _ensure_market_shadow_sample_worker(self) -> None:
        """Create the bounded writer once; never make market analysis await the DB."""

        for name, default in (
            ("_market_shadow_sample_write_success_count", 0),
            ("_market_shadow_sample_write_failure_count", 0),
            ("_market_shadow_sample_queue_enqueued_count", 0),
            ("_market_shadow_sample_queue_dropped_count", 0),
            ("_market_shadow_sample_write_last_error", None),
            ("_market_shadow_sample_write_last_finished_at", None),
        ):
            if not hasattr(self, name):
                setattr(self, name, default)
        queue = getattr(self, "_market_shadow_sample_queue", None)
        if queue is None:
            queue = asyncio.Queue(maxsize=256)
            self._market_shadow_sample_queue = queue
        task = getattr(self, "_market_shadow_sample_worker_task", None)
        if task is None or task.done():
            try:
                task = asyncio.create_task(self._market_shadow_sample_worker_loop())
            except RuntimeError:
                return
            self._market_shadow_sample_worker_task = task
            task.add_done_callback(_consume_task_result)

    async def _market_shadow_sample_worker_loop(self) -> None:
        queue = getattr(self, "_market_shadow_sample_queue", None)
        if queue is None:
            return
        while bool(getattr(self, "_running", True)) or not queue.empty():
            try:
                payload = await asyncio.wait_for(queue.get(), timeout=1.0)
            except TimeoutError:
                continue
            try:
                last_error: Exception | None = None
                for attempt in range(3):
                    try:
                        await asyncio.wait_for(
                            self.shadow_backtest_service.create(**payload),
                            timeout=15.0,
                        )
                        self._market_shadow_sample_write_success_count = (
                            int(getattr(self, "_market_shadow_sample_write_success_count", 0) or 0)
                            + 1
                        )
                        self._market_shadow_sample_write_last_finished_at = datetime.now(UTC)
                        self._market_shadow_sample_write_last_error = None
                        last_error = None
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        last_error = exc
                        if attempt < 2:
                            await asyncio.sleep(0.25 * (attempt + 1))
                if last_error is not None:
                    self._market_shadow_sample_write_failure_count = (
                        int(getattr(self, "_market_shadow_sample_write_failure_count", 0) or 0) + 1
                    )
                    self._market_shadow_sample_write_last_finished_at = datetime.now(UTC)
                    self._market_shadow_sample_write_last_error = safe_error_text(
                        last_error, limit=180
                    )
                    logger.error(
                        "market shadow sample write exhausted retries; durable recovery will retry",
                        decision_id=payload.get("decision_id"),
                        symbol=getattr(payload.get("decision"), "symbol", None),
                        error=self._market_shadow_sample_write_last_error,
                    )
            finally:
                queue.task_done()

    async def _persist_market_shadow_sample(
        self,
        *,
        decision_id: int | None,
        decision: DecisionOutput,
        feature_vector: Any,
        model_mode: str,
        local_ai_tools_context: dict[str, Any] | None,
        ml_signal_context: dict[str, Any] | None = None,
    ) -> bool:
        """Queue one delayed label and return immediately to the market round."""

        self._ensure_market_shadow_sample_worker()
        queue = getattr(self, "_market_shadow_sample_queue", None)
        if queue is None:
            return False
        payload = {
            "decision_id": decision_id,
            "decision": decision,
            "feature_vector": feature_vector,
            "execution_mode": model_mode,
            "analysis_type": "market",
            "local_ai_tools_context": local_ai_tools_context,
            "ml_signal_context": ml_signal_context,
        }
        try:
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            self._market_shadow_sample_queue_dropped_count = (
                int(getattr(self, "_market_shadow_sample_queue_dropped_count", 0) or 0) + 1
            )
            self._market_shadow_sample_write_last_error = "queue_full"
            logger.error(
                "market shadow sample queue full; durable decision recovery will repair it",
                symbol=decision.symbol,
                decision_id=decision_id,
            )
            return False
        self._market_shadow_sample_queue_enqueued_count = (
            int(getattr(self, "_market_shadow_sample_queue_enqueued_count", 0) or 0) + 1
        )
        return True

    def _shadow_backtest_maintenance_status(self) -> dict[str, Any]:
        task = getattr(self, "_shadow_backtest_update_task", None)
        started_at = getattr(self, "_shadow_backtest_update_last_started_at", None)
        finished_at = getattr(self, "_shadow_backtest_update_last_finished_at", None)
        running_seconds = None
        if isinstance(started_at, datetime) and (
            not isinstance(finished_at, datetime) or finished_at < started_at
        ):
            running_seconds = round(max((datetime.now(UTC) - started_at).total_seconds(), 0.0), 3)
        return {
            "read_only": True,
            "is_entry_gate": False,
            "scheduler": "independent_periodic_single_flight",
            "scheduled_interval_seconds": SHADOW_BACKTEST_MARKET_UPDATE_INTERVAL_SECONDS,
            "running": bool(task is not None and not task.done()),
            "running_seconds": running_seconds,
            "last_started_at": started_at.isoformat() if isinstance(started_at, datetime) else None,
            "last_finished_at": (
                finished_at.isoformat() if isinstance(finished_at, datetime) else None
            ),
            "last_completed_count": getattr(self, "_shadow_backtest_update_last_count", None),
            "last_error": getattr(self, "_shadow_backtest_update_last_error", None),
            "success_count": int(getattr(self, "_shadow_backtest_update_success_count", 0) or 0),
            "failure_count": int(getattr(self, "_shadow_backtest_update_failure_count", 0) or 0),
            "market_shadow_sample_write": {
                "success_count": int(
                    getattr(self, "_market_shadow_sample_write_success_count", 0) or 0
                ),
                "failure_count": int(
                    getattr(self, "_market_shadow_sample_write_failure_count", 0) or 0
                ),
                "last_finished_at": (
                    getattr(self, "_market_shadow_sample_write_last_finished_at", None).isoformat()
                    if isinstance(
                        getattr(self, "_market_shadow_sample_write_last_finished_at", None),
                        datetime,
                    )
                    else None
                ),
                "last_error": getattr(self, "_market_shadow_sample_write_last_error", None),
                "queue_size": (
                    getattr(
                        getattr(self, "_market_shadow_sample_queue", None), "qsize", lambda: 0
                    )()
                ),
                "queue_enqueued_count": int(
                    getattr(self, "_market_shadow_sample_queue_enqueued_count", 0) or 0
                ),
                "queue_dropped_count": int(
                    getattr(self, "_market_shadow_sample_queue_dropped_count", 0) or 0
                ),
                "recovery_last_result": getattr(
                    self, "_market_shadow_sample_recovery_last_result", None
                ),
                "recovery_last_started_at": (
                    getattr(
                        self, "_market_shadow_sample_recovery_last_started_at", None
                    ).isoformat()
                    if isinstance(
                        getattr(self, "_market_shadow_sample_recovery_last_started_at", None),
                        datetime,
                    )
                    else None
                ),
                "recovery_next_allowed_at": (
                    getattr(
                        self, "_market_shadow_sample_recovery_next_allowed_at", None
                    ).isoformat()
                    if isinstance(
                        getattr(self, "_market_shadow_sample_recovery_next_allowed_at", None),
                        datetime,
                    )
                    else None
                ),
                "recovery_throttled_count": int(
                    getattr(self, "_market_shadow_sample_recovery_throttled_count", 0) or 0
                ),
            },
            "diagnostic_boundary": (
                "影子复盘维护只负责训练/记忆回灌，不是开仓门槛；market-only 轮次只触发后台刷新，"
                "不能同步拖慢 market AI 启动。"
            ),
        }

    def _consume_shadow_backtest_update_result(self, task: asyncio.Task) -> None:
        finished_at = datetime.now(UTC)
        self._shadow_backtest_update_last_finished_at = finished_at
        try:
            completed_count = int(task.result() or 0)
        except asyncio.CancelledError:
            if getattr(self, "_shadow_backtest_update_task", None) is task:
                self._shadow_backtest_update_task = None
            return
        except Exception as exc:
            self._shadow_backtest_update_last_error = safe_error_text(exc, limit=180)
            self._shadow_backtest_update_failure_count = (
                int(getattr(self, "_shadow_backtest_update_failure_count", 0) or 0) + 1
            )
        else:
            self._shadow_backtest_update_last_error = None
            self._shadow_backtest_update_last_count = completed_count
            self._shadow_backtest_update_success_count = (
                int(getattr(self, "_shadow_backtest_update_success_count", 0) or 0) + 1
            )
        if getattr(self, "_shadow_backtest_update_task", None) is task:
            self._shadow_backtest_update_task = None

    async def _update_shadow_backtests_for_round(
        self,
        *,
        analysis_scope: str,
        results: dict[str, Any],
    ) -> None:
        """Run shadow-backtest maintenance without blocking market entry discovery."""

        task = getattr(self, "_shadow_backtest_update_task", None)
        if task is not None and not task.done():
            results["shadow_backtest_maintenance"] = self._shadow_backtest_maintenance_status()
            return
        if analysis_scope == "market":
            now = datetime.now(UTC)
            next_allowed = getattr(self, "_shadow_backtest_market_next_allowed_at", None)
            if isinstance(next_allowed, datetime) and now < next_allowed:
                self._shadow_backtest_market_throttled_count = (
                    int(getattr(self, "_shadow_backtest_market_throttled_count", 0) or 0) + 1
                )
                results["shadow_backtest_maintenance"] = {
                    **self._shadow_backtest_maintenance_status(),
                    "started_in_background": False,
                    "throttled": True,
                    "scope": analysis_scope,
                    "next_allowed_at": next_allowed.isoformat(),
                    "scheduled_interval_seconds": SHADOW_BACKTEST_MARKET_UPDATE_INTERVAL_SECONDS,
                }
                return
            self._shadow_backtest_market_next_allowed_at = now + timedelta(
                seconds=SHADOW_BACKTEST_MARKET_UPDATE_INTERVAL_SECONDS
            )

        update_limit = (
            SHADOW_BACKTEST_MARKET_BACKGROUND_UPDATE_LIMIT
            if analysis_scope == "market"
            else SHADOW_BACKTEST_FOREGROUND_UPDATE_LIMIT
        )
        task = asyncio.create_task(
            self._run_shadow_backtest_update(
                limit=update_limit,
            )
        )
        self._shadow_backtest_update_task = task
        task.add_done_callback(self._consume_shadow_backtest_update_result)
        # Hand control to the newly-created worker once so callers can
        # observe the task as running before the next scheduler round.
        await asyncio.sleep(0)
        results["shadow_backtest_maintenance"] = {
            **self._shadow_backtest_maintenance_status(),
            "started_in_background": True,
            "update_limit": update_limit,
            "scope": analysis_scope,
            "scheduled_interval_seconds": (
                SHADOW_BACKTEST_MARKET_UPDATE_INTERVAL_SECONDS
                if analysis_scope == "market"
                else 0.0
            ),
        }

    async def _run_stale_entry_candidate_expire(self) -> int:
        self._stale_entry_expire_last_started_at = datetime.now(UTC)
        return await self.stale_entry_candidate_expirer.expire()

    def _stale_entry_candidate_maintenance_status(self) -> dict[str, Any]:
        task = getattr(self, "_stale_entry_expire_task", None)
        started_at = getattr(self, "_stale_entry_expire_last_started_at", None)
        finished_at = getattr(self, "_stale_entry_expire_last_finished_at", None)
        running_seconds = None
        if isinstance(started_at, datetime) and (
            not isinstance(finished_at, datetime) or finished_at < started_at
        ):
            running_seconds = round(max((datetime.now(UTC) - started_at).total_seconds(), 0.0), 3)
        return {
            "read_only": True,
            "is_entry_gate": False,
            "running": bool(task is not None and not task.done()),
            "running_seconds": running_seconds,
            "last_started_at": started_at.isoformat() if isinstance(started_at, datetime) else None,
            "last_finished_at": (
                finished_at.isoformat() if isinstance(finished_at, datetime) else None
            ),
            "last_expired_count": getattr(self, "_stale_entry_expire_last_count", None),
            "last_error": getattr(self, "_stale_entry_expire_last_error", None),
            "success_count": int(getattr(self, "_stale_entry_expire_success_count", 0) or 0),
            "failure_count": int(getattr(self, "_stale_entry_expire_failure_count", 0) or 0),
            "maintenance_scope": STALE_ENTRY_EXPIRE_BACKGROUND_LIMIT_DESCRIPTION,
            "diagnostic_boundary": (
                "过期开仓候选维护只负责补齐旧候选终态和清理旧等待状态，不是开仓门槛；"
                "交易主轮次只触发后台单飞维护，不能同步拖慢 market AI 或持仓复盘。"
            ),
        }

    def _consume_stale_entry_candidate_expire_result(self, task: asyncio.Task) -> None:
        finished_at = datetime.now(UTC)
        self._stale_entry_expire_last_finished_at = finished_at
        try:
            expired_count = int(task.result() or 0)
        except asyncio.CancelledError:
            if getattr(self, "_stale_entry_expire_task", None) is task:
                self._stale_entry_expire_task = None
            return
        except Exception as exc:
            self._stale_entry_expire_last_error = safe_error_text(exc, limit=180)
            self._stale_entry_expire_failure_count = (
                int(getattr(self, "_stale_entry_expire_failure_count", 0) or 0) + 1
            )
        else:
            self._stale_entry_expire_last_error = None
            self._stale_entry_expire_last_count = expired_count
            self._stale_entry_expire_success_count = (
                int(getattr(self, "_stale_entry_expire_success_count", 0) or 0) + 1
            )
        if getattr(self, "_stale_entry_expire_task", None) is task:
            self._stale_entry_expire_task = None

    async def _update_stale_entry_candidates_for_round(
        self,
        *,
        results: dict[str, Any],
    ) -> None:
        """Trigger stale-entry cleanup without spending the trading round budget."""

        task = getattr(self, "_stale_entry_expire_task", None)
        if task is not None and not task.done():
            results["stale_entry_maintenance"] = self._stale_entry_candidate_maintenance_status()
            return

        task = asyncio.create_task(self._run_stale_entry_candidate_expire())
        self._stale_entry_expire_task = task
        task.add_done_callback(self._consume_stale_entry_candidate_expire_result)
        results["stale_entry_maintenance"] = {
            **self._stale_entry_candidate_maintenance_status(),
            "started_in_background": True,
        }

    def strategy_learning_context_timeout_seconds(self) -> float:
        """Return the hard budget for strategy-learning context in the trading loop."""

        interval = max(10.0, float(settings.decision_interval_seconds or 60))
        configured = float(DEFAULT_TRADING_PARAMS.strategy_learning.runtime_context_timeout_seconds)
        return max(0.5, min(configured, interval * 0.20))

    def strategy_learning_context_wait_timeout_seconds(
        self,
        analysis_scope: str | None = None,
    ) -> float:
        """Return how long the current round may wait for learning context."""

        base_timeout = self.strategy_learning_context_timeout_seconds()
        scope = analysis_scope or _analysis_scope_context.get()
        if scope == "market":
            interval = max(10.0, float(settings.decision_interval_seconds or 60))
            return max(0.5, min(base_timeout, interval * 0.06, 3.0))
        return base_timeout

    def strategy_learning_perf_timeout_seconds(self) -> float:
        """Return the short budget for historical performance context."""

        timeout = max(
            0.2,
            float(DEFAULT_TRADING_PARAMS.strategy_learning.runtime_perf_timeout_seconds),
        )
        if _analysis_scope_context.get() == "market":
            return min(timeout, 0.35)
        return timeout

    def strategy_learning_account_timeout_seconds(self) -> float:
        """Return the short budget for account-equity context."""

        return max(
            0.2,
            float(DEFAULT_TRADING_PARAMS.strategy_learning.runtime_account_timeout_seconds),
        )

    def _safe_get_strategy_context_stage(self) -> str | None:
        """Read the active loop stage for the current scope without breaking execution."""

        try:
            resolved_scope = _analysis_scope_context.get() or "full"
            state = self._runtime_state(resolved_scope)
            stage = getattr(state, "current_stage", None)
            return str(stage) if stage else None
        except Exception:
            return None

    def _safe_set_strategy_context_stage(self, stage: str) -> None:
        """Update strategy-context diagnostics without breaking the trading decision path."""

        try:
            self._set_loop_stage(stage, heartbeat=False)
        except Exception:
            logger.debug("strategy context stage update skipped", stage=stage)

    async def _bounded_strategy_context_value(
        self,
        label: str,
        awaitable: Any,
        fallback: Any,
        timeout_seconds: float,
        timings: dict[str, Any] | None = None,
    ) -> Any:
        """Read optional strategy context without letting slow IO block the round."""

        started_monotonic = asyncio.get_running_loop().time()
        queue_started_monotonic = started_monotonic
        queue_wait_seconds = 0.0
        status = "ok"
        gate = self._strategy_context_io_gate()
        acquired = False
        task: asyncio.Task[Any] | None = None
        try:
            self._safe_set_strategy_context_stage(f"strategy_context:{label}")
            budget_seconds = max(float(timeout_seconds), 0.0)
            try:
                await asyncio.wait_for(gate.acquire(), timeout=budget_seconds)
                acquired = True
            except TimeoutError:
                if inspect.iscoroutine(awaitable):
                    awaitable.close()
                status = "queue_timeout"
                logger.warning(
                    "strategy context database queue timed out; using baseline value",
                    stage=label,
                    timeout_seconds=round(budget_seconds, 3),
                )
                return fallback
            queue_wait_seconds = max(
                asyncio.get_running_loop().time() - queue_started_monotonic,
                0.0,
            )
            remaining_seconds = max(budget_seconds - queue_wait_seconds, 0.0)
            if remaining_seconds <= 0.0:
                if inspect.iscoroutine(awaitable):
                    awaitable.close()
                status = "queue_timeout"
                return fallback
            task = asyncio.ensure_future(awaitable)
            done, pending = await asyncio.wait(
                {task},
                timeout=remaining_seconds,
            )
            if pending:
                # Strategy context is optional and must not wait for a slow
                # HTTP/model cancellation path before the next round proceeds.
                for pending_task in pending:
                    pending_task.cancel()
                    pending_task.add_done_callback(_consume_task_result)
                await asyncio.sleep(0)
                status = "timeout"
                logger.warning(
                    "strategy context stage timed out; using baseline value",
                    stage=label,
                    timeout_seconds=round(budget_seconds, 3),
                )
                return fallback
            return next(iter(done)).result()
        except asyncio.CancelledError:
            if task is not None and not task.done():
                task.cancel()
                task.add_done_callback(_consume_task_result)
            raise
        except Exception as exc:
            status = "error"
            logger.warning(
                "strategy context stage failed; using baseline value",
                stage=label,
                error=safe_error_text(exc),
            )
            return fallback
        finally:
            if acquired:
                gate.release()
            if timings is not None:
                elapsed = max(asyncio.get_running_loop().time() - started_monotonic, 0.0)
                timings[label] = {
                    "duration_seconds": round(elapsed, 6),
                    "queue_wait_seconds": round(queue_wait_seconds, 6),
                    "timeout_seconds": round(max(float(timeout_seconds), 0.0), 6),
                    "status": status,
                }

    async def _bounded_market_context_value(
        self,
        label: str,
        awaitable: Any,
        fallback: Any,
        *,
        deadline_monotonic: float,
        timeout_seconds: float,
        timings: list[dict[str, Any]] | None = None,
        timeout_fallback: Any | None = None,
    ) -> Any:
        """Bound optional per-symbol context to the shared market-AI deadline."""

        loop = asyncio.get_running_loop()
        started_monotonic = loop.time()
        requested_timeout = max(float(timeout_seconds or 0.0), 0.0)
        remaining_seconds = max(float(deadline_monotonic) - started_monotonic, 0.0)
        allowed_timeout = min(
            requested_timeout,
            max(remaining_seconds - MARKET_CONTEXT_DEADLINE_RESERVE_SECONDS, 0.0),
        )
        status = "ok"
        task: asyncio.Task[Any] | None = None
        try:
            if allowed_timeout <= 0.0:
                if inspect.iscoroutine(awaitable):
                    awaitable.close()
                status = "analysis_budget_deferred"
                return fallback
            task = asyncio.ensure_future(awaitable)
            done, pending = await asyncio.wait({task}, timeout=allowed_timeout)
            if pending:
                # Optional context must never hold the market round open while
                # an HTTP client or model server finishes cancellation.  Send
                # cancellation and detach immediately; the task callback
                # consumes any late result/exception without blocking the
                # latency-sensitive analysis path.
                for pending_task in pending:
                    pending_task.cancel()
                    pending_task.add_done_callback(_consume_task_result)
                # Give cooperative coroutines one scheduling turn to observe
                # cancellation, while never waiting for user cleanup.
                await asyncio.sleep(0)
                status = "timeout"
                logger.warning(
                    "market context stage timed out; using observation fallback",
                    stage=label,
                    timeout_seconds=round(allowed_timeout, 3),
                    remaining_seconds=round(remaining_seconds, 3),
                )
                return timeout_fallback if timeout_fallback is not None else fallback
            return next(iter(done)).result()
        except asyncio.CancelledError:
            # A watchdog may cancel the whole market round while this optional
            # context is in flight. Detach the child task before propagating
            # cancellation so the next round cannot inherit an orphaned task.
            if task is not None and not task.done():
                task.cancel()
                task.add_done_callback(_consume_task_result)
            raise
        except Exception as exc:
            status = "error"
            logger.warning(
                "market context stage failed; using observation fallback",
                stage=label,
                error=safe_error_text(exc),
            )
            return fallback
        finally:
            if timings is not None:
                timings.append(
                    {
                        "stage": label,
                        "status": status,
                        "duration_seconds": round(max(loop.time() - started_monotonic, 0.0), 6),
                        "requested_timeout_seconds": round(requested_timeout, 6),
                        "allowed_timeout_seconds": round(allowed_timeout, 6),
                        "remaining_seconds_at_start": round(remaining_seconds, 6),
                    }
                )

    async def _market_local_ml_context_value(
        self,
        feature: Any,
        *,
        lock_wait_seconds: float,
        remaining_seconds_at_start: float,
        timings: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Load local ML context in parallel with independent memory context."""

        started = asyncio.get_running_loop().time()
        value = await self._local_ml_signal_context(
            feature,
            lock_wait_seconds=lock_wait_seconds,
        )
        timings.append(
            {
                "stage": "local_ml_context",
                "status": str(value.get("status") or "ok"),
                "duration_seconds": round(
                    max(asyncio.get_running_loop().time() - started, 0.0),
                    6,
                ),
                "allowed_lock_wait_seconds": round(lock_wait_seconds, 6),
                "remaining_seconds_at_start": round(
                    remaining_seconds_at_start,
                    6,
                ),
            }
        )
        return value

    def _strategy_context_io_gate(self) -> asyncio.Semaphore:
        """Bound concurrent history queries shared by market and position loops."""

        gate = getattr(self, "_strategy_context_io_semaphore", None)
        if isinstance(gate, asyncio.Semaphore):
            return gate
        gate = asyncio.Semaphore(STRATEGY_CONTEXT_IO_CONCURRENCY)
        self._strategy_context_io_semaphore = gate
        return gate

    def _strategy_learning_refresh_tasks(self) -> dict[str, asyncio.Task]:
        tasks = getattr(self, "_strategy_learning_context_refresh_tasks", None)
        if isinstance(tasks, dict):
            return tasks
        tasks = {}
        self._strategy_learning_context_refresh_tasks = tasks
        return tasks

    def _strategy_learning_context_cache_store(self) -> dict[str, Any]:
        cache = getattr(self, "_strategy_learning_context_cache", None)
        if isinstance(cache, dict):
            return cache
        cache = {}
        self._strategy_learning_context_cache = cache
        return cache

    def _strategy_context_performance_snapshot_store(self) -> dict[str, Any]:
        cache = getattr(self, "_strategy_context_performance_snapshot_cache", None)
        if isinstance(cache, dict):
            return cache
        cache = {}
        self._strategy_context_performance_snapshot_cache = cache
        return cache

    def _strategy_context_performance_refresh_tasks(self) -> dict[str, asyncio.Task]:
        tasks = getattr(self, "_strategy_context_performance_refresh_task_store", None)
        if isinstance(tasks, dict):
            return tasks
        tasks = {}
        self._strategy_context_performance_refresh_task_store = tasks
        return tasks

    async def _refresh_strategy_context_performance_value(
        self,
        label: str,
        loader: Any,
    ) -> tuple[str, bool, Any, dict[str, Any]]:
        """Load one optional performance value outside the analysis-round budget."""

        loop = asyncio.get_running_loop()
        started = loop.time()
        gate = self._strategy_context_io_gate()
        timeout_seconds = (
            CONTINUOUS_MODEL_WEIGHT_EVIDENCE_REFRESH_TIMEOUT_SECONDS
            if label == "continuous_model_weight_evidence"
            else STRATEGY_CONTEXT_PERFORMANCE_REFRESH_TIMEOUT_SECONDS
        )
        acquired = False
        queue_wait_seconds = 0.0
        status = "ok"
        error = ""
        try:
            await asyncio.wait_for(
                gate.acquire(),
                timeout=timeout_seconds,
            )
            acquired = True
            queue_wait_seconds = max(loop.time() - started, 0.0)
            remaining_seconds = max(
                timeout_seconds - queue_wait_seconds,
                0.0,
            )
            if remaining_seconds <= 0.0:
                status = "queue_timeout"
                error = "background_refresh_queue_timeout"
                return (
                    label,
                    False,
                    None,
                    {
                        "status": status,
                        "duration_seconds": round(max(loop.time() - started, 0.0), 6),
                        "queue_wait_seconds": round(queue_wait_seconds, 6),
                        "error": error,
                    },
                )
            value = await asyncio.wait_for(
                loader(),
                timeout=remaining_seconds,
            )
            return (
                label,
                True,
                value,
                {
                    "status": status,
                    "duration_seconds": round(max(loop.time() - started, 0.0), 6),
                    "queue_wait_seconds": round(queue_wait_seconds, 6),
                },
            )
        except TimeoutError:
            status = "queue_timeout" if not acquired else "timeout"
            error = (
                "background_refresh_queue_timeout" if not acquired else "background_refresh_timeout"
            )
        except Exception as exc:
            status = "error"
            error = safe_error_text(exc, limit=160)
        finally:
            if acquired:
                gate.release()

        logger.warning(
            "strategy context performance refresh failed",
            stage=label,
            status=status,
            error=error,
        )
        return (
            label,
            False,
            None,
            {
                "status": status,
                "duration_seconds": round(max(loop.time() - started, 0.0), 6),
                "queue_wait_seconds": round(queue_wait_seconds, 6),
                "error": error,
            },
        )

    def _start_strategy_context_performance_refresh(self, mode: str) -> asyncio.Task:
        """Start one bounded performance snapshot refresh per execution mode."""

        selected_mode = "live" if mode == "live" else "paper"
        tasks = self._strategy_context_performance_refresh_tasks()
        existing = tasks.get(selected_mode)
        if existing is not None and not existing.done():
            return existing

        async def _refresh() -> dict[str, Any]:
            loaders = {
                "position_performance": lambda: self._strategy_context_position_performance(
                    selected_mode
                ),
                "model_contribution_perf": lambda: self._recent_model_contribution_performance(
                    selected_mode
                ),
                "execution_trade_calibration": lambda: self._execution_trade_calibration(
                    selected_mode
                ),
            }
            if selected_mode == "paper":
                loaders["paper_training_settlements"] = load_paper_training_profiles
            if (
                selected_mode == "paper"
                and getattr(self, "continuous_model_weight_evidence_service", None) is not None
            ):
                loaders["continuous_model_weight_evidence"] = lambda: (
                    self._continuous_model_weight_evidence("paper")
                )
            rows = await asyncio.gather(
                *[
                    self._refresh_strategy_context_performance_value(label, loader)
                    for label, loader in loaders.items()
                ]
            )
            cache = self._strategy_context_performance_snapshot_store()
            previous = cache.get(selected_mode)
            previous_values = (
                dict(previous.get("values") or {}) if isinstance(previous, dict) else {}
            )
            values = dict(previous_values)
            timings: dict[str, Any] = {}
            successful_count = 0
            failed_labels: list[str] = []
            for label, succeeded, value, timing in rows:
                if label == "position_performance":
                    for performance_label in (
                        "daily_perf",
                        "today_side_perf",
                        "multiday_side_perf",
                        "symbol_side_perf",
                    ):
                        timings[performance_label] = {
                            **timing,
                            "source": "shared_position_performance_snapshot",
                        }
                else:
                    timings[label] = timing
                if succeeded:
                    if label == "position_performance":
                        bundle = self._safe_dict(value)
                        for performance_label in (
                            "daily_perf",
                            "today_side_perf",
                            "multiday_side_perf",
                            "symbol_side_perf",
                        ):
                            values[performance_label] = self._json_safe_payload(
                                self._safe_dict(bundle.get(performance_label))
                            )
                            successful_count += 1
                    else:
                        values[label] = self._json_safe_payload(value)
                        successful_count += 1
                else:
                    if label == "position_performance":
                        failed_labels.extend(
                            (
                                "daily_perf",
                                "today_side_perf",
                                "multiday_side_perf",
                                "symbol_side_perf",
                            )
                        )
                    else:
                        failed_labels.append(label)

            if successful_count:
                version = int(previous.get("version") or 0) + 1 if isinstance(previous, dict) else 1
                entry = {
                    "created_at": datetime.now(UTC),
                    "values": values,
                    "version": version,
                    "refresh_timings": timings,
                    "failed_labels": failed_labels,
                }
                cache[selected_mode] = entry
                return entry

            if isinstance(previous, dict):
                entry = {
                    **previous,
                    "refresh_timings": timings,
                    "failed_labels": failed_labels,
                    "last_refresh_failed_at": datetime.now(UTC),
                }
                cache[selected_mode] = entry
                return entry

            return {
                "created_at": None,
                "values": {},
                "version": 0,
                "refresh_timings": timings,
                "failed_labels": failed_labels,
            }

        task = asyncio.create_task(_refresh())
        tasks[selected_mode] = task
        task.add_done_callback(_consume_task_result)
        return task

    async def _prime_strategy_context_performance_snapshot(self, mode: str) -> None:
        """Warm the shared performance snapshot before analysis loops begin."""

        task = self._start_strategy_context_performance_refresh(mode)
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=10.0)
        except TimeoutError:
            logger.warning(
                "strategy context performance warmup continues in background",
                mode=mode,
            )
        except Exception as exc:
            logger.warning(
                "strategy context performance warmup failed",
                mode=mode,
                error=safe_error_text(exc),
            )

    def _recent_strategy_context_performance_snapshot(
        self,
        mode: str,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Return the latest performance snapshot with explicit freshness semantics."""

        selected_mode = "live" if mode == "live" else "paper"
        entry = self._strategy_context_performance_snapshot_store().get(selected_mode)
        if not isinstance(entry, dict):
            return None, {
                "status": "baseline_background_refresh",
                "source": "background_performance_snapshot",
                "available": False,
                "version": 0,
            }
        created_at = entry.get("created_at")
        values = entry.get("values")
        if not isinstance(created_at, datetime) or not isinstance(values, dict):
            return None, {
                "status": "baseline_background_refresh",
                "source": "background_performance_snapshot",
                "available": False,
                "version": int(entry.get("version") or 0),
            }
        age_seconds = max((datetime.now(UTC) - created_at).total_seconds(), 0.0)
        if age_seconds > STRATEGY_CONTEXT_PERFORMANCE_SNAPSHOT_MAX_STALE_SECONDS:
            return None, {
                "status": "expired_background_refresh",
                "source": "background_performance_snapshot",
                "available": False,
                "version": int(entry.get("version") or 0),
                "age_seconds": round(age_seconds, 3),
            }
        return dict(values), {
            "status": (
                "fresh"
                if age_seconds <= STRATEGY_CONTEXT_PERFORMANCE_SNAPSHOT_FRESH_SECONDS
                else "stale"
            ),
            "source": "background_performance_snapshot",
            "available": True,
            "version": int(entry.get("version") or 0),
            "age_seconds": round(age_seconds, 3),
            "failed_labels": list(entry.get("failed_labels") or []),
            "last_refresh_timings": dict(entry.get("refresh_timings") or {}),
        }

    def _start_strategy_learning_context_refresh(
        self,
        *,
        mode: str,
        analysis_scope: str | None = None,
        strategy_learning: Any,
        context: dict[str, Any],
        open_positions: list[dict[str, Any]],
    ) -> asyncio.Task:
        selected_mode = "live" if mode == "live" else "paper"
        tasks = self._strategy_learning_refresh_tasks()
        existing = tasks.get(selected_mode)
        if existing is not None and not existing.done():
            return existing

        async def _refresh() -> dict[str, Any]:
            ml_signal_service = getattr(self, "ml_signal_service", None)
            model_strategy_blueprint = (
                ml_signal_service.strategy_blueprint() if ml_signal_service is not None else {}
            )
            learned_context = await strategy_learning.apply_to_strategy_context(
                mode=selected_mode,
                strategy_context=dict(context),
                open_positions=open_positions,
                model_strategy_blueprint=model_strategy_blueprint,
                model_predictor=(
                    ml_signal_service.predict if ml_signal_service is not None else None
                ),
                limit=DEFAULT_TRADING_PARAMS.strategy_learning.runtime_context_row_limit,
                include_historical_replay=False,
            )
            champion = self._safe_dict(learned_context.get("paper_strategy_champion"))
            if selected_mode == "paper" and champion.get("model_rollback_required") is True:
                if ml_signal_service is not None:
                    rollback_result = await asyncio.to_thread(
                        ml_signal_service.rollback_to_strategy_model,
                        champion.get("model_rollback_target_version"),
                    )
                else:
                    rollback_result = {
                        "rolled_back": False,
                        "reason": "ml_signal_service_unavailable",
                    }
                champion["model_rollback"] = rollback_result
                learned_context["paper_strategy_champion"] = champion
                learning = self._safe_dict(learned_context.get("strategy_learning"))
                learning["paper_strategy_champion"] = champion
                learned_context["strategy_learning"] = learning
            learned_context["strategy_learning_cache_status"] = "fresh"
            learned_context["strategy_learning_runtime_timeout_seconds"] = (
                self.strategy_learning_context_wait_timeout_seconds(analysis_scope)
            )
            self._strategy_learning_context_cache_store()[selected_mode] = {
                "created_at": datetime.now(UTC),
                "context": self._json_safe_payload(learned_context),
            }
            return learned_context

        task = asyncio.create_task(_refresh())
        tasks[selected_mode] = task
        task.add_done_callback(_consume_task_result)
        return task

    @staticmethod
    def _round_elapsed_seconds(started_at: datetime) -> float:
        return max((datetime.now(UTC) - started_at).total_seconds(), 0.0)

    @staticmethod
    def _remaining_monotonic_seconds(deadline: float | None) -> float | None:
        if deadline is None:
            return None
        return max(float(deadline) - asyncio.get_running_loop().time(), 0.0)

    def _position_review_stage_timeout_seconds(
        self,
        deadline: float | None,
        *,
        fallback_timeout: float | None = None,
        strategy_context: dict[str, Any] | None = None,
        stage: str | None = None,
        symbol: str | None = None,
    ) -> float:
        stage_timeout = max(
            0.25,
            float(fallback_timeout or self.position_review_stage_timeout_seconds()),
        )
        del strategy_context, symbol
        remaining = self._remaining_monotonic_seconds(deadline)
        if remaining is None:
            return stage_timeout
        reserve_ratio = 0.25
        if str(stage or "").lower() == "position_review_decision":
            reserve_ratio = 0.18
        reserve = min(2.0, max(0.25, stage_timeout * 0.03), remaining * reserve_ratio)
        return max(0.0, min(stage_timeout, remaining - reserve))

    @staticmethod
    def _position_review_group_deadline(
        round_deadline: float | None,
        groups_remaining: int,
    ) -> float | None:
        """Share the remaining position-round budget fairly across unreviewed groups."""

        if round_deadline is None:
            return None
        loop = asyncio.get_running_loop()
        now = loop.time()
        remaining = max(float(round_deadline) - now, 0.0)
        group_budget = remaining / max(1, int(groups_remaining or 1))
        return min(float(round_deadline), now + group_budget)

    def _position_review_slow_group_capacity(
        self,
        round_deadline: float | None,
    ) -> int | None:
        """Limit slow reviews to the groups that can fit before the round watchdog."""

        remaining = self._remaining_monotonic_seconds(round_deadline)
        if remaining is None:
            return None
        stage_budget = max(self.position_review_stage_timeout_seconds(), 0.25)
        return max(1, int(remaining // stage_budget))

    def _append_position_review_budget_warning(
        self,
        *,
        results: dict[str, Any] | None,
        stage: str,
        symbol: str | None,
        remaining_seconds: float | None,
    ) -> None:
        if results is None:
            return
        symbol_label = symbol or "ALL"
        message = (
            f"持仓复盘本轮预算不足：{symbol_label} / {stage} 已顺延到下一轮；"
            "系统会用最新持仓和行情重新复盘。"
        )
        diagnostic = {
            "stage": stage,
            "kind": "position_review_round_budget_exhausted",
            "symbol": symbol_label,
            "remaining_budget_seconds": (
                round(float(remaining_seconds), 3) if remaining_seconds is not None else None
            ),
            "message": message,
        }
        results.setdefault("position_review_diagnostics", []).append(diagnostic)
        results.setdefault("warnings", []).append(
            {
                "model": "position_review",
                "symbol": symbol_label,
                "warning": message,
            }
        )

    def _round_budget_exhausted(self, started_at: datetime) -> bool:
        return self._round_elapsed_seconds(started_at) >= self.market_round_time_budget_seconds()

    def _market_ai_budget_exhausted(
        self,
        market_ai_started_at: datetime,
        *,
        strategy_context: dict[str, Any] | None = None,
        market_symbol_count: int | None = None,
    ) -> bool:
        if market_symbol_count is None:
            return self._round_elapsed_seconds(
                market_ai_started_at
            ) >= self.market_round_time_budget_seconds(
                strategy_context=strategy_context,
                market_symbol_count=market_symbol_count,
            )
        return (
            self._market_ai_budget_defer_reason(
                market_ai_started_at,
                strategy_context=strategy_context,
                market_symbol_count=market_symbol_count,
            )
            is not None
        )

    def _market_ai_budget_defer_reason(
        self,
        market_ai_started_at: datetime,
        *,
        strategy_context: dict[str, Any] | None = None,
        market_symbol_count: int | None = None,
    ) -> str | None:
        elapsed_seconds = self._round_elapsed_seconds(market_ai_started_at)
        budget_seconds = self.market_round_time_budget_seconds(
            strategy_context=strategy_context,
            market_symbol_count=market_symbol_count,
        )
        if elapsed_seconds >= budget_seconds:
            return "time_budget_exhausted"
        reserve_seconds = self.market_symbol_start_reserve_seconds(
            strategy_context=strategy_context,
            market_symbol_count=market_symbol_count,
        )
        if (budget_seconds - elapsed_seconds) < reserve_seconds:
            return "next_symbol_start_reserve"
        return None

    async def _runtime_heartbeat_loop(self) -> None:
        """Keep split-process dashboard heartbeat fresh while a round is busy."""

        while self._running:
            self._write_runtime_heartbeat()
            await asyncio.sleep(5.0)

    async def _okx_authoritative_sync_loop(self) -> None:
        """Continuously align current local open positions with OKX facts."""

        while self._running:
            interval = self.okx_authoritative_sync_interval_seconds()
            started_at = datetime.now(UTC)
            self._okx_authoritative_sync_started_at = started_at
            try:
                sync_timeout_seconds = self.okx_authoritative_sync_timeout_seconds()
                position_result = await asyncio.wait_for(
                    self.okx_sync_service.reconcile_positions(
                        "auto okx authoritative sync",
                        timeout_seconds=sync_timeout_seconds,
                        lock_wait_seconds=0.1,
                        record_timeout_error=False,
                    ),
                    timeout=sync_timeout_seconds + 2.0,
                )
                result = list(position_result) if isinstance(position_result, list) else []
                order_fact_result = getattr(self, "_okx_order_fact_sync_last_row", None)
                if isinstance(order_fact_result, dict):
                    result.append(order_fact_result)
                self._start_okx_order_fact_sync_background()
                finished_at = datetime.now(UTC)
                self._okx_authoritative_sync_last_success_at = finished_at
                self._okx_authoritative_sync_last_error = None
                self._okx_authoritative_sync_last_duration_seconds = round(
                    (finished_at - started_at).total_seconds(),
                    6,
                )
                self._okx_authoritative_sync_last_result_count = (
                    len(result) if isinstance(result, list) else None
                )
                result_summary = self._okx_authoritative_sync_result_summary(result)
                self._okx_authoritative_sync_last_result_kinds = result_summary["kinds"]
                self._okx_authoritative_sync_last_requires_attention_count = result_summary[
                    "requires_attention_count"
                ]
                self._okx_authoritative_sync_last_degraded_count = result_summary["degraded_count"]
                self._okx_authoritative_sync_last_samples = result_summary["samples"]
                self._okx_authoritative_sync_success_count = (
                    int(getattr(self, "_okx_authoritative_sync_success_count", 0) or 0) + 1
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                finished_at = datetime.now(UTC)
                self._okx_authoritative_sync_last_failure_at = finished_at
                self._okx_authoritative_sync_last_error = safe_error_text(exc, limit=180)
                self._okx_authoritative_sync_last_duration_seconds = round(
                    (finished_at - started_at).total_seconds(),
                    6,
                )
                self._okx_authoritative_sync_failure_count = (
                    int(getattr(self, "_okx_authoritative_sync_failure_count", 0) or 0) + 1
                )
                logger.warning(
                    "auto OKX authoritative sync failed",
                    error=self._okx_authoritative_sync_last_error,
                )
            await asyncio.sleep(interval)

    async def enforce_sl_tp_for_position_review(
        self,
        feature_vectors: dict[str, Any],
        *,
        open_positions: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Enforce stop-loss/take-profit through a position-review boundary."""

        if open_positions is not None and self._callable_accepts_keyword(
            self._enforce_sl_tp,
            "open_positions",
        ):
            return await self._enforce_sl_tp(feature_vectors, open_positions=open_positions)
        return await self._enforce_sl_tp(feature_vectors)

    async def open_positions_context_for_position_review(
        self,
        *,
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Return open-position context for the position-review service."""

        if force_refresh:
            return await self.okx_sync_service.get_open_positions_context(force_refresh=True)
        return await self.okx_sync_service.get_open_positions_context()

    async def review_open_positions_for_position_service(
        self,
        open_positions: list[dict[str, Any]],
        feature_vectors: dict[str, Any],
        *,
        results: dict[str, Any],
        round_decision_ids: set[int],
        position_entry_pause_reason: str | None,
        max_groups_override: int,
        round_deadline_monotonic: float | None = None,
    ) -> tuple[list[tuple[str, str, DecisionOutput, Any, int | None]], set[tuple[str, str]]]:
        """Create position-review candidates through an explicit boundary."""

        review_kwargs = {
            "results": results,
            "round_decision_ids": round_decision_ids,
            "position_entry_pause_reason": position_entry_pause_reason,
            "max_groups_override": max_groups_override,
        }
        try:
            from inspect import Parameter, signature

            parameters = signature(self._review_open_positions).parameters
            if any(
                parameter.kind == Parameter.VAR_KEYWORD or name == "round_deadline_monotonic"
                for name, parameter in parameters.items()
            ):
                review_kwargs["round_deadline_monotonic"] = round_deadline_monotonic
        except (TypeError, ValueError):
            review_kwargs["round_deadline_monotonic"] = round_deadline_monotonic

        return await self._review_open_positions(
            open_positions,
            feature_vectors,
            **review_kwargs,
        )

    async def claim_analysis_symbol(self, symbol: str, scope: str) -> bool:
        """Claim an analysis symbol through an explicit analysis-service boundary."""

        return await self._try_claim_analysis_symbol(symbol, scope)

    def normalize_position_symbol(self, symbol: str | None) -> str:
        """Normalize position symbols through an explicit boundary."""

        return self._normalize_position_symbol(symbol)

    async def execute_position_review_candidate(
        self,
        symbol: str,
        model_name: str,
        decision: DecisionOutput,
        assessment: Any,
        decision_db_id: int | None,
        results: dict[str, Any],
        *,
        open_positions: list[dict[str, Any]] | None = None,
    ) -> ExecutionResult | None:
        """Execute a position-review candidate through an explicit boundary."""

        pending_reason = (
            "本轮还在分析或排队中：持仓复盘候选已进入执行队列，正在等待执行链路空闲并继续完成风控复核；"
            "尚未开始向 OKX 提交订单。"
        )
        if decision_db_id is not None:
            await self._mark_decision_reason(decision_db_id, pending_reason)
        try:
            execution_result = await await_entry_execution_handoff(
                self._execute_candidate(
                    symbol,
                    model_name,
                    decision,
                    assessment,
                    decision_db_id,
                    results,
                    open_positions=open_positions,
                ),
                symbol=symbol,
                model_name=model_name,
                action=decision.action.value,
                source="position_review_candidate",
            )
        except HandoffTimeoutError as exc:
            reason = (
                "本轮执行仍在处理中：持仓复盘执行交接在 "
                f"{exc.timeout_seconds:.0f} 秒硬期限内未收口，交易所/本地订单结果未知；"
                "系统已释放本轮调度并保留 pending/unknown 状态，后续对账继续确认。"
            )
            logger.error(
                "position review execution handoff timed out",
                symbol=symbol,
                model=model_name,
                action=decision.action.value,
                decision_id=decision_db_id,
                timeout_seconds=exc.timeout_seconds,
            )
            if decision_db_id is not None:
                timeout_data = {
                    "skip_kind": "position_review_execution_handoff_timeout",
                    "result_status": "unknown",
                    "handoff_timeout_seconds": exc.timeout_seconds,
                    "source": "position_review_candidate",
                }
                await self._record_and_persist_decision_stage(
                    decision_db_id,
                    decision,
                    DecisionStage.EXCHANGE_SUBMIT,
                    DecisionStageStatus.PENDING,
                    reason,
                    timeout_data,
                )
                await self._record_and_persist_decision_stage(
                    decision_db_id,
                    decision,
                    DecisionStage.EXCHANGE_SUBMIT,
                    DecisionStageStatus.UNKNOWN,
                    "本轮已停止等待执行交接，交易所回报仍待后续对账确认。",
                    timeout_data,
                )
                await self._mark_decision_reason(decision_db_id, reason)
            results.setdefault("decisions", []).append(
                {
                    "model": model_name,
                    "symbol": symbol,
                    "action": decision.action.value,
                    "approved": True,
                    "executed": False,
                    "execution_status": "unknown",
                    "reason": reason,
                }
            )
            return None
        except asyncio.CancelledError:
            reason = (
                "持仓复盘候选已经进入执行链路，但本轮任务被外层超时保护取消；"
                "系统已等待下单链路尽量收口，仍未拿到最终结果，本次旧候选不再继续等待。"
            )
            if decision_db_id is not None:
                await self._record_and_persist_decision_stage(
                    decision_db_id,
                    decision,
                    DecisionStage.EXCHANGE_SUBMIT,
                    DecisionStageStatus.FAILED,
                    reason,
                    {
                        "skip_kind": "position_review_execution_cancelled",
                        "source": "position_review_candidate",
                    },
                )
                await self._mark_decision_reason(decision_db_id, reason)
            raise
        except Exception as exc:
            reason = (
                "持仓复盘候选进入执行链路后异常中断："
                f"{safe_error_text(exc, limit=160)}。系统已跳过本次旧候选，下一轮会重新复盘。"
            )
            if decision_db_id is not None:
                await self._record_and_persist_decision_stage(
                    decision_db_id,
                    decision,
                    DecisionStage.EXCHANGE_SUBMIT,
                    DecisionStageStatus.FAILED,
                    reason,
                    {
                        "skip_kind": "position_review_execution_error",
                        "source": "position_review_candidate",
                    },
                )
                await self._mark_decision_reason(decision_db_id, reason)
            raise

        if decision_db_id is not None:
            await self.decision_final_state_ensurer.ensure(
                decision_db_id,
                symbol,
                model_name,
                decision,
                results,
            )
        return execution_result

    def record_round_error(self, reason: str) -> None:
        """Record the latest loop error through an explicit service boundary."""

        error_text = str(reason)[:300]
        scope = _analysis_scope_context.get()
        self._runtime_state(scope).last_error = error_text
        if scope == "full":
            self._last_round_error = error_text
        self._write_runtime_heartbeat()

    def increment_decision_count(self) -> None:
        """Increment the decision counter through an explicit service boundary."""

        self._decision_count += 1

    def _manual_trade_execution_processor(self) -> ManualTradeExecutionProcessor:
        """Return the manual execution processor, creating it for lightweight test objects."""

        processor = getattr(self, "manual_trade_execution_processor", None)
        if processor is None:
            processor = ManualTradeExecutionProcessor(
                decision_logger=self._log_decision,
                decision_count_incrementer=self.increment_decision_count,
                candidate_executor=self._execute_candidate,
                is_paper_provider=lambda: mode_manager.is_paper,
            )
            self.manual_trade_execution_processor = processor
        return processor

    def _fast_risk_exit_execution_processor(self) -> FastRiskExitExecutionProcessor:
        """Return the fast-risk execution processor, creating it for lightweight tests."""

        processor = getattr(self, "fast_risk_exit_execution_processor", None)
        if processor is None:
            processor = FastRiskExitExecutionProcessor(
                model_execution_mode_provider=self._get_model_execution_mode,
                decision_logger=self._log_decision,
                decision_count_incrementer=self.increment_decision_count,
                candidate_executor=self._execute_candidate,
                exchange_confirmed_checker=self._is_exchange_confirmed_execution,
                exit_progress_checker=self._is_exit_progress_execution,
                profit_exit_recorder=self.position_profit_peaks.remember_profit_exit,
                risk_event_logger=self._log_risk_event,
                rejected_execution_factory=self._rejected_execution_result,
                trade_logger=self._log_trade,
                decision_reason_marker=self._mark_decision_reason,
                execution_reason_provider=self._execution_reason_from_result,
            )
            self.fast_risk_exit_execution_processor = processor
        return processor

    async def paper_positions_for_context(self) -> list[dict[str, Any]]:
        """Return no in-memory paper positions in Phase 3 OKX-backed mode.

        OKX native positions are the only trading-context truth.  This method
        stays as a compatibility boundary for older tests/callers, but it must
        not read PaperExecutor memory or local synthetic positions.
        """

        return []

    def active_okx_for_current_mode(self) -> OKXExecutor | None:
        """Return the OKX executor for the currently selected trading mode."""

        return self._okx_live if mode_manager.mode.value == "live" else self._okx_paper

    def active_okx_for_mode(self, mode: str) -> OKXExecutor | None:
        """Return an already-initialized OKX executor for a specific mode."""

        selected_mode = "live" if mode == "live" else "paper"
        return self._okx_live if selected_mode == "live" else self._okx_paper

    def paper_okx_for_reconciliation(self) -> OKXExecutor | None:
        """Return the OKX demo executor used for paper-position reconciliation."""

        return self._okx_paper

    def okx_executor_for_dashboard(self, mode: str) -> OKXExecutor | None:
        """Return an existing OKX executor for dashboard reads without initializing one."""

        selected_mode = "live" if mode == "live" else "paper"
        return self._okx_live if selected_mode == "live" else self._okx_paper

    def record_position_profit_peak(self, **kwargs: Any) -> dict[str, Any]:
        """Update the in-memory profit peak through an explicit boundary."""

        return self.position_profit_peaks.update(**kwargs)

    def prune_position_profit_peaks(self, open_positions: list[dict[str, Any]]) -> None:
        """Prune stale in-memory profit peaks through an explicit boundary."""

        self.position_profit_peaks.prune(open_positions)

    async def fresh_feature_vector_for_price_recheck(self, symbol: str) -> Any | None:
        """Fetch a fresh feature vector through an explicit sync-service boundary."""

        return await self._fresh_feature_vector_for_price_recheck(symbol)

    async def log_exchange_sync_close_decision(self, **kwargs: Any) -> int | None:
        """Record exchange-sync close decisions through an explicit boundary."""

        return await self._log_exchange_sync_close_decision(**kwargs)

    async def record_trade_reflection_in_session(
        self,
        session: Any,
        pos: Any,
        **kwargs: Any,
    ) -> None:
        """Record trade reflection through an explicit sync-service boundary."""

        await self.expert_memory_service.record_trade_reflection_in_session(session, pos, **kwargs)

    async def get_okx_balance_snapshot_for_mode(
        self,
        mode: str,
    ) -> dict[str, Any] | None:
        """Return OKX balance snapshots through a public dashboard boundary."""

        return await self._get_okx_balance_snapshot_for_mode(mode)

    def peek_okx_balance_snapshot_for_mode(
        self,
        mode: str,
        *,
        allow_stale: bool = True,
    ) -> dict[str, Any] | None:
        """Return the last cached OKX balance snapshot without making a network call."""

        selected_mode = "live" if mode == "live" else "paper"
        fresh_snapshot = self._cached_okx_balance_snapshot(
            selected_mode,
            max_age_seconds=OKX_BALANCE_SNAPSHOT_FRESH_SECONDS,
        )
        if fresh_snapshot or not allow_stale:
            return fresh_snapshot
        return self._cached_okx_balance_snapshot(
            selected_mode,
            max_age_seconds=OKX_BALANCE_SNAPSHOT_STALE_SECONDS,
            stale_reason="cached OKX balance snapshot",
        )

    async def completed_shadow_backtest_total(self) -> int:
        """Return completed shadow-backtest count through a public dashboard boundary."""

        return await self._completed_shadow_backtest_total()

    def reset_decision_runtime_state(self) -> None:
        """Reset in-memory decision counters after dashboard record deletion."""

        self._decision_count = 0
        self._recent_decisions = []
        selector = getattr(self, "market_analysis_selector", None)
        if selector is not None:
            selector.clear()

    def get_model_execution_mode(self, model_name: str) -> str:
        """Return model execution mode through an explicit execution-service boundary."""

        return self._get_model_execution_mode(model_name)

    async def log_risk_event(
        self,
        event_type: str,
        symbol: str,
        details: str,
        model_name: str,
        severity: str = "warn",
    ) -> None:
        """Persist risk events through an explicit execution-service boundary."""

        await self._log_risk_event(event_type, symbol, details, model_name, severity)

    async def record_and_persist_decision_stage(
        self,
        decision_id: int | None,
        decision: DecisionOutput,
        stage: str,
        status: str,
        reason: str | None,
        data: dict[str, Any] | None = None,
        *,
        duration_sec: float | None = None,
    ) -> dict[str, Any]:
        """Record decision-stage telemetry through an explicit boundary."""

        try:
            return await self._record_and_persist_decision_stage(
                decision_id,
                decision,
                stage,
                status,
                reason,
                data,
                duration_sec=duration_sec,
            )
        except TypeError as exc:
            if "duration_sec" not in str(exc):
                raise
            return await self._record_and_persist_decision_stage(
                decision_id,
                decision,
                stage,
                status,
                reason,
                data,
            )

    async def mark_decision_reason(self, decision_id: int, reason: str | None) -> None:
        """Persist execution reason through an explicit execution-service boundary."""

        await self._mark_decision_reason(decision_id, reason)

    async def mark_decision_raw_response(
        self,
        decision_id: int,
        raw_response: dict[str, Any] | None,
    ) -> None:
        """Persist decision raw response through an explicit boundary."""

        await self._mark_decision_raw_response(decision_id, raw_response)

    def position_review_alert_context(
        self,
        decision: DecisionOutput,
    ) -> dict[str, Any] | None:
        """Expose position-review alert context through an explicit boundary."""

        return self.position_review_risk_alert_policy.alert_context(decision)

    async def log_position_review_risk_result(
        self,
        decision: DecisionOutput,
        model_name: str,
        result_text: str | None = None,
        execution_result: ExecutionResult | None = None,
    ) -> None:
        """Persist position-review risk outcomes through an explicit boundary."""

        alert = self.position_review_alert_context(decision)
        if not alert:
            return

        if execution_result is not None:
            result_text = self.position_review_risk_alert_policy.execution_result_text(
                decision,
                execution_result,
                self._execution_reason_from_result,
            )

        await self._log_risk_event(
            "position_review_warning",
            decision.symbol,
            self.position_review_risk_alert_policy.risk_event_detail(
                decision,
                alert,
                result_text,
            ),
            model_name,
            severity="critical" if decision.is_exit else "warn",
        )

    async def duplicate_decision_order_reason(
        self,
        decision_id: int,
        decision: DecisionOutput,
    ) -> str | None:
        """Check duplicate decision orders through an explicit execution boundary."""

        return await self._duplicate_decision_order_reason(decision_id, decision)

    async def get_okx_executor_for_mode(self, mode: str) -> OKXExecutor:
        """Return OKX executor through an explicit execution-service boundary."""

        return await self._get_okx_executor_for_mode(mode)

    async def allocated_order_balance(
        self,
        model_mode: str,
        decision: DecisionOutput | None = None,
    ) -> float | None:
        """Return allocated order balance through an explicit execution boundary."""

        selected_mode = "live" if model_mode == "live" else "paper"
        if _analysis_scope_context.get() == "market":
            cached_snapshot = self.peek_okx_balance_snapshot_for_mode(selected_mode)
            if cached_snapshot:
                return max(tradeable_balance_from_snapshot(cached_snapshot), 0.0)
            self._schedule_okx_balance_snapshot_refresh_for_new_pair_pause(selected_mode)
            logger.warning(
                "market entry sizing skipped fresh OKX balance pull because cache is cold",
                mode=selected_mode,
                symbol=getattr(decision, "symbol", None),
                policy="background_refresh_and_no_order_until_balance_cache",
            )
            return 0.0
        return await self.account_accounting_service.allocated_order_balance(
            model_mode,
            decision,
        )

    async def entry_exchange_risk_facts(
        self,
        model_mode: str,
        decision: DecisionOutput,
        open_positions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Load the OKX-native facts consumed by authoritative entry sizing."""

        executor = await self._get_okx_executor_for_mode(model_mode)
        facts = await executor.entry_risk_facts(decision.symbol, open_positions)
        if not isinstance(facts, dict):
            return {}

        facts = await self._hydrate_entry_balance_facts(model_mode, facts)
        return self._entry_facts_with_verified_balance(model_mode, facts, pre_order=False)

    async def pre_order_execution_facts(
        self,
        model_mode: str,
        decision: DecisionOutput,
    ) -> dict[str, Any]:
        """Load immediate native market and account cost facts before submit."""

        symbol = self._normalize_position_symbol(decision.symbol)
        restricted = self._entry_unavailable_cache_for_mode(model_mode).get(symbol)
        if is_okx_pair_compliance_restriction(restricted):
            return {
                "production_eligible": False,
                "available": False,
                "reason": "okx_entry_pair_compliance_restricted",
            }
        market_analysis_reason = self._market_analysis_only_entry_reason(
            decision,
            model_mode=model_mode,
        )
        if market_analysis_reason:
            logger.info(
                "market analysis-only entry stopped before pre-order refresh",
                mode=model_mode,
                symbol=decision.symbol,
                reason=market_analysis_reason,
            )
            return {
                "production_eligible": False,
                "available": False,
                "reason": "market_analysis_only",
                "reasons": ["market_analysis_only"],
                "block_reasons": ["market_analysis_only"],
            }

        executor = await self._get_okx_executor_for_mode(model_mode)
        side = "long" if decision.action == Action.LONG else "short"
        facts = await executor.pre_order_execution_facts(decision.symbol, side)
        if not isinstance(facts, dict):
            return {}

        # A pre-order capability or environment rejection can happen during
        # the immediate refresh without reaching ``place_order``. Feed every
        # retryable capability result into the same short-lived candidate-pool
        # cache used by shortlist probes; otherwise an incompatible symbol can
        # be re-selected on every market round until the final gate rejects it
        # again. Definitive 51001 responses still use the longer cache TTL.
        unavailable_ttl = entry_instrument_unavailable_cache_ttl(facts)
        if unavailable_ttl is not None:
            self._remember_unavailable_entry_symbol(
                model_mode,
                decision.symbol,
                facts,
                ttl_seconds=unavailable_ttl,
            )

        facts = await self._hydrate_entry_balance_facts(model_mode, facts)
        return self._entry_facts_with_verified_balance(model_mode, facts, pre_order=True)

    async def _hydrate_entry_balance_facts(
        self,
        model_mode: str,
        facts: dict[str, Any],
    ) -> dict[str, Any]:
        """Complete one transiently empty native balance fact from the shared provider."""

        if balance_snapshot_verified(facts.get("balance_snapshot")):
            return facts
        reason_text = str(
            facts.get("reason")
            or self._safe_dict(facts.get("policy_provenance")).get("fallback_reason")
            or ""
        )
        missing_balance = (
            "account_equity_missing" in reason_text
            or "available_margin_missing" in reason_text
            or self._safe_float(facts.get("account_equity_usdt"), 0.0) <= 0.0
            or self._safe_float(facts.get("available_margin_usdt"), 0.0) <= 0.0
        )
        if not missing_balance:
            return facts
        # Preserve the existing cache provenance when a verified snapshot is
        # already available; the downstream boundary annotates its age and
        # final-recheck requirement precisely.
        cached = self.peek_okx_balance_snapshot_for_mode(
            "live" if model_mode == "live" else "paper",
            allow_stale=True,
        )
        if balance_snapshot_verified(cached):
            return facts
        snapshot = await self._get_okx_balance_snapshot_for_mode(
            "live" if model_mode == "live" else "paper",
            allow_stale_while_refresh=False,
        )
        if not balance_snapshot_verified(snapshot):
            return facts
        repaired = dict(facts)
        repaired["balance_snapshot"] = dict(snapshot)
        repaired["account_equity_usdt"] = max(
            self._safe_float(snapshot.get("equity"), 0.0),
            0.0,
        )
        repaired["available_margin_usdt"] = max(
            self._safe_float(snapshot.get("free"), 0.0),
            0.0,
        )
        repaired["balance_source"] = "shared_okx_balance_provider"
        repaired["requires_final_balance_recheck"] = True
        reasons = [
            item.strip()
            for item in reason_text.split(",")
            if item.strip()
            and "account_equity_missing" not in item
            and "available_margin_missing" not in item
        ]
        repaired["production_eligible"] = not reasons
        repaired["reason"] = (
            ",".join(reasons) if reasons else ("okx_native_entry_facts_ready_shared_balance")
        )
        provenance = dict(self._safe_dict(repaired.get("policy_provenance")))
        provenance.update(
            {
                "balance_source": "shared_okx_balance_provider",
                "requires_final_balance_recheck": True,
                "fallback_reason": ",".join(reasons),
            }
        )
        repaired["policy_provenance"] = provenance
        return repaired

    def _entry_facts_with_verified_balance(
        self,
        model_mode: str,
        facts: dict[str, Any],
        *,
        pre_order: bool,
    ) -> dict[str, Any]:
        """Use one bounded account-fact policy for sizing and pre-order checks."""

        selected_mode = "live" if model_mode == "live" else "paper"
        balance_snapshot = facts.get("balance_snapshot")
        if balance_snapshot_verified(balance_snapshot):
            self._remember_okx_balance_snapshot_for_mode(selected_mode, balance_snapshot)
            return facts
        prefix = "okx_pre_order_" if pre_order else "okx_"
        balance_reasons = {
            f"{prefix}account_equity_missing",
            f"{prefix}available_margin_missing",
        }
        provenance = dict(self._safe_dict(facts.get("policy_provenance")))
        original_reasons = str(
            (facts.get("reason") if pre_order else provenance.get("fallback_reason")) or ""
        ).split(",")
        recovery_reason = balance_snapshot_recovery_reason(balance_snapshot)
        if not recovery_reason or not balance_reasons.intersection(original_reasons):
            return facts
        cached = self.peek_okx_balance_snapshot_for_mode(selected_mode, allow_stale=True)
        if not isinstance(cached, dict):
            return facts
        cached_equity = max(self._safe_float(cached.get("equity"), 0.0), 0.0)
        cached_free = max(self._safe_float(cached.get("free"), 0.0), 0.0)
        if cached_equity <= 0 or cached_free <= 0:
            return facts
        cache_entry = getattr(self, "_okx_balance_snapshot_cache", {}).get(selected_mode)
        fetched_at = cache_entry.get("fetched_at") if isinstance(cache_entry, dict) else None
        if not isinstance(fetched_at, datetime):
            return facts
        cache_age = max(
            (datetime.now(UTC) - fetched_at).total_seconds(),
            0.0,
        )
        if cache_age > OKX_BALANCE_SNAPSHOT_STALE_SECONDS:
            return facts
        sync_status = self._okx_authoritative_sync_status_payload()
        sync_state = str(sync_status.get("status") or "").lower()
        if (
            sync_state in {"paused", "disabled", "error"}
            and sync_status.get("fresh_success_available") is not True
            and cache_age > OKX_BALANCE_SNAPSHOT_FRESH_SECONDS
        ):
            return facts

        repaired = dict(facts)
        repaired["balance_snapshot"] = {
            **cached,
            "source": "cached_okx_balance_snapshot",
            "stale": bool(cached.get("stale") or cache_age > OKX_BALANCE_SNAPSHOT_FRESH_SECONDS),
            "stale_age_seconds": round(cache_age, 3),
            "stale_reason": recovery_reason,
        }
        repaired["account_equity_usdt"] = cached_equity
        repaired["available_margin_usdt"] = cached_free
        repaired["balance_source"] = "cached_okx_balance_snapshot"
        repaired["balance_snapshot_age_seconds"] = round(cache_age, 3)
        repaired["requires_final_balance_recheck"] = True
        reasons = [item for item in original_reasons if item and item not in balance_reasons]
        repaired["production_eligible"] = not reasons
        if pre_order:
            repaired["reason"] = (
                "okx_native_pre_order_execution_facts_ready_cached_balance"
                if not reasons
                else ",".join(reasons)
            )
        provenance.update(
            {
                "source": "okx_native_market_facts_and_cached_verified_balance",
                "fallback_reason": ",".join(reasons) if reasons else recovery_reason,
                "balance_source": "cached_okx_balance_snapshot",
                "balance_snapshot_age_seconds": round(cache_age, 3),
                "requires_final_balance_recheck": True,
            }
        )
        repaired["policy_provenance"] = provenance
        logger.warning(
            "reused recently verified OKX balance for entry facts",
            mode=selected_mode,
            stage="pre_order" if pre_order else "sizing",
            age_seconds=round(cache_age, 3),
            final_recheck_required=True,
        )
        return repaired

    def rejected_execution_result(self, decision: DecisionOutput, reason: str) -> ExecutionResult:
        """Build rejected execution results through an explicit boundary."""

        return self._rejected_execution_result(decision, reason)

    def attach_execution_leverage_summary(
        self,
        decision: DecisionOutput,
        execution_result: ExecutionResult,
        ai_requested_leverage: float,
    ) -> None:
        """Attach leverage telemetry through an explicit execution boundary."""

        self._attach_execution_leverage_summary(
            decision,
            execution_result,
            ai_requested_leverage,
        )

    def execution_reason_from_result(self, execution_result: ExecutionResult | None) -> str:
        """Return execution reason text through an explicit execution boundary."""

        return self._execution_reason_from_result(execution_result)

    async def mark_decision_pending_execution(self, decision_id: int, reason: str) -> None:
        """Mark pending execution through an explicit execution-service boundary."""

        await self._mark_decision_pending_execution(decision_id, reason)

    async def evaluate_entry_execution_policy(
        self,
        decision: DecisionOutput,
        model_name: str,
        model_mode: str,
        open_positions: list[dict[str, Any]] | None,
    ) -> PolicyGateResult:
        """Apply current exchange/account safety before the return policy."""

        if decision.is_entry:
            # This is the last shared entry boundary before ExecutionService
            # requests an exchange executor.  Candidate filters cover the
            # normal market path, but manual/recovery/review callers can enter
            # here directly; observation-only provenance must therefore be
            # enforced again at this boundary.
            market_analysis_reason = self._market_analysis_only_entry_reason(
                decision,
                model_mode=model_mode,
            )
            if market_analysis_reason:
                return PolicyGateResult.block(
                    "market_analysis_only",
                    market_analysis_reason,
                    {
                        "stage_status": "blocked",
                        "skip_kind": "market_analysis_only",
                        "execution_blocker": "market_analysis_only",
                    },
                )
            # Market analysis can take longer than one position-sync interval.
            # Refresh the authoritative snapshot immediately before the final
            # entry policy so a position opened by another round cannot be
            # mistaken for an empty account.
            if getattr(self, "okx_sync_service", None) is not None:
                paper_contract = ensure_normal_paper_trade_contract(decision, model_mode)
                training_entry = paper_contract.get("selection_reason") == "paper_training_entry"
                pending_orders = []
                if training_entry:
                    try:
                        async with asyncio.timeout(5.0):
                            executor = await self.get_okx_executor_for_mode("paper")
                            pending_orders = await executor.get_open_orders_strict()
                        if not isinstance(pending_orders, list) or any(
                            not isinstance(order, dict) for order in pending_orders
                        ):
                            raise ValueError("invalid pending order snapshot")
                    except Exception as exc:
                        logger.warning(
                            "paper training pending entry snapshot unavailable",
                            error=safe_error_text(exc, limit=160),
                        )
                        return PolicyGateResult.block(
                            "paper_training_pending_orders_unavailable",
                            "模拟训练暂时无法核实待成交订单，本次信号保留为观察。",
                            {"stage_status": "skipped"},
                        )
                try:
                    if training_entry:
                        # A fill arriving during the pending read can also appear in
                        # the later position snapshot. Count it once by symbol.
                        refreshed_positions = (
                            await self.okx_sync_service.get_open_positions_context(
                                force_refresh=True
                            )
                        )
                    else:
                        refreshed_positions = await self.open_positions_context_for_execution()
                except Exception as exc:
                    return PolicyGateResult.block(
                        "entry_position_snapshot_unavailable",
                        f"entry execution position snapshot refresh failed: {safe_error_text(exc, limit=160)}",
                        {
                            "stage_status": "blocked",
                            "execution_blocker": "entry_position_snapshot_unavailable",
                        },
                    )
                if not isinstance(refreshed_positions, list):
                    return PolicyGateResult.block(
                        "entry_position_snapshot_unavailable",
                        "entry execution position snapshot refresh returned invalid data",
                        {
                            "stage_status": "blocked",
                            "execution_blocker": "entry_position_snapshot_unavailable",
                        },
                    )
                if open_positions is None:
                    open_positions = refreshed_positions
                else:
                    open_positions[:] = refreshed_positions

                entry_capacity = getattr(self, "entry_capacity", None)
                if entry_capacity is not None:
                    capacity_reason = entry_capacity.reason(
                        model_name,
                        decision,
                        refreshed_positions,
                        entry_capacity.empty_staged_counts(),
                    )
                    if capacity_reason:
                        return PolicyGateResult.block(
                            "entry_capacity",
                            capacity_reason,
                            {
                                "stage_status": "blocked",
                                "execution_blocker": "entry_capacity",
                                "open_positions_refreshed": True,
                            },
                        )
                    training_capacity = (
                        entry_capacity.paper_training_review_capacity(
                            decision,
                            refreshed_positions,
                            pending_orders=pending_orders,
                        )
                        if model_mode == "paper"
                        else None
                    )
                    if (
                        training_capacity is not None
                        and training_capacity["same_symbol_pending_entry"]
                    ):
                        return PolicyGateResult.block(
                            "paper_training_same_symbol_pending_entry",
                            "该交易对已有待成交开仓单，本次模拟训练信号保留为观察。",
                            {"stage_status": "skipped", **training_capacity},
                        )
                    if training_capacity is not None and not training_capacity["passed"]:
                        side_capacity_full = (
                            training_capacity.get("block_reason")
                            == "paper_training_same_side_capacity_full"
                        )
                        logger.info("paper training review capacity full", **training_capacity)
                        return PolicyGateResult.block(
                            training_capacity.get("block_reason")
                            or "paper_training_review_capacity_full",
                            "同方向训练仓位已达上限，本次模拟训练信号继续用于观察。"
                            if side_capacity_full
                            else "持仓复盘名额已满，本次模拟训练信号继续用于观察。",
                            {"stage_status": "skipped", **training_capacity},
                        )
            okx_sync_reason = self._okx_authoritative_sync_entry_block_reason()
            if okx_sync_reason:
                return PolicyGateResult.block(
                    "okx_authoritative_sync_unhealthy",
                    okx_sync_reason,
                    {
                        "stage_status": "blocked",
                        "okx_authoritative_sync": self._okx_authoritative_sync_status_payload(),
                        "execution_blocker": "okx_authoritative_sync_unhealthy",
                    },
                )
        return await self.entry_execution_pipeline.evaluate(
            decision,
            model_name,
            model_mode,
            open_positions,
        )

    async def _production_trade_gate_model_status(self) -> dict[str, Any]:
        ml_signal_service = getattr(self, "ml_signal_service", None)
        if ml_signal_service is None:
            return {}
        try:
            status = ml_signal_service.status()
            if inspect.isawaitable(status):
                status = await status
        except Exception as exc:
            return {
                "available": False,
                "status": "error",
                "reason": safe_error_text(exc),
            }
        return self._safe_dict(status)

    def _production_trade_gate_model_payload(
        self,
        *,
        model_name: str,
        model_mode: str,
        ml_status: dict[str, Any],
    ) -> dict[str, Any]:
        activation = self._safe_dict(ml_status.get("artifact_activation_manifest"))
        metrics = dict(self._safe_dict(ml_status.get("metrics")))
        for key in (
            "sample_count",
            "production_sample_count",
            "closed_trade_sample_count",
            PROFIT_TRAINING_TARGET,
            "expected_net_return_pct",
            "avg_return_pct",
            "top_avg_return_pct",
            "return_lcb_pct",
            "top_return_lcb_pct",
            "top_long_return_lcb_pct",
            "top_short_return_lcb_pct",
            "profit_factor",
            "top_profit_factor",
            "top_long_profit_factor",
            "top_short_profit_factor",
        ):
            if key not in metrics and ml_status.get(key) not in (None, ""):
                metrics[key] = ml_status.get(key)
        live_ml_authorized = ml_status.get("live_ml_ready") is True
        return {
            "artifact_lifecycle": (
                activation.get("activation_stage")
                or ml_status.get("artifact_lifecycle")
                or ("active" if live_ml_authorized else "shadow")
            ),
            "live_ml_ready": live_ml_authorized,
            "model_name": model_name,
            "model_mode": model_mode,
            "metrics": metrics,
            "ml_status": ml_status,
        }

    @staticmethod
    def _okx_credential_presence(mode: str) -> dict[str, Any]:
        selected_mode = "live" if str(mode).lower() == "live" else "paper"
        credentials = settings.get_okx_credentials(selected_mode)
        required_fields = ("api_key", "api_secret", "passphrase")
        missing_fields = [
            field for field in required_fields if not str(credentials.get(field) or "").strip()
        ]
        return {
            "mode": selected_mode,
            "configured": not missing_fields,
            "missing_fields": missing_fields,
        }

    async def production_trade_gate_snapshot(
        self,
        decision: DecisionOutput,
        model_name: str,
        model_mode: str,
        open_positions: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Build the unified production trade gate snapshot before submit."""

        raw = self._safe_dict(decision.raw_response)
        candidate = self._safe_dict(raw.get("authoritative_return_candidate"))
        side_evidence = self._safe_dict(candidate.get("side_evidence"))
        live_ml_contract = self._safe_dict(raw.get("live_ml_profit_contract"))
        current_decision_metrics = dict(side_evidence)
        current_decision_metrics.update(live_ml_contract)
        source_count = self._safe_float(
            current_decision_metrics.get("production_source_count")
            or current_decision_metrics.get("return_source_count")
            or current_decision_metrics.get("sample_count"),
            0.0,
        )
        if source_count:
            current_decision_metrics["production_sample_count"] = int(source_count)
            current_decision_metrics["sample_count"] = int(source_count)

        sync_reason = self._okx_authoritative_sync_entry_block_reason()
        okx_payload = self._okx_authoritative_sync_status_payload()
        selected_mode = "live" if str(model_mode).lower() == "live" else "paper"
        credential_presence = self._okx_credential_presence(selected_mode)
        sync_status = str(okx_payload.get("status") or "").lower()
        degraded_with_fresh_success = bool(
            sync_status == "degraded"
            and okx_payload.get("fresh_success_available") is True
            and okx_payload.get("last_failure_covered_by_fresh_success") is True
        )
        current_state_verified = bool(
            sync_reason is None and (sync_status == "ok" or degraded_with_fresh_success)
        )
        okx_healthy = bool(
            selected_mode == "live" and credential_presence["configured"] and current_state_verified
        )
        breaker_state = self.risk_engine.circuit_breaker.get_state()
        daily_pnl = self._safe_float(breaker_state.get("daily_pnl"), 0.0) or 0.0
        ml_status = await self._production_trade_gate_model_status()
        gate = evaluate_production_trade_gate(
            okx={
                "execution_mode": selected_mode,
                "credentials_configured": credential_presence["configured"],
                "missing_credential_fields": credential_presence["missing_fields"],
                "healthy": okx_healthy,
                "ok": okx_healthy,
                "can_open_new_entries": okx_healthy,
                "status": sync_status or "unavailable",
                "fresh_success_available": okx_payload.get("fresh_success_available") is True,
                "last_failure_covered_by_fresh_success": (
                    okx_payload.get("last_failure_covered_by_fresh_success") is True
                ),
                "reason": (
                    "okx_live_credentials_missing"
                    if not credential_presence["configured"]
                    else sync_reason
                ),
                "authoritative_sync": okx_payload,
            },
            risk={
                "blocked": self.risk_engine.circuit_breaker.is_open,
                "risk_blocked": self.risk_engine.circuit_breaker.is_open,
                "reason": breaker_state.get("tripped_reason"),
                "open_position_count": len(
                    [
                        position
                        for position in (open_positions or [])
                        if self._safe_dict(position).get("is_open", True) is not False
                    ]
                ),
                "daily_loss_usdt": max(-daily_pnl, 0.0),
                "breaker": breaker_state,
            },
            model=self._production_trade_gate_model_payload(
                model_name=model_name,
                model_mode=model_mode,
                ml_status=ml_status,
            ),
            training={
                "source": "decision_raw_response",
                "current_decision_return_evidence": current_decision_metrics,
                "quality_report": self._safe_dict(raw.get("quality_report")),
            },
            settings={
                "rules_canary_enabled": settings.live_rules_canary_enabled,
                "rules_canary_risk": {
                    "max_notional_usdt": settings.live_rules_canary_max_notional_usdt,
                    "max_open_positions": settings.live_rules_canary_max_open_positions,
                    "max_daily_loss_usdt": settings.live_rules_canary_max_daily_loss_usdt,
                },
            },
        )
        return gate.to_dict()

    async def log_trade(
        self,
        execution_result: ExecutionResult,
        model_name: str,
        decision: DecisionOutput,
        decision_id: int | None = None,
    ) -> None:
        """Persist trade logs through an explicit execution-service boundary."""

        await self._log_trade(execution_result, model_name, decision, decision_id)

    def is_exchange_confirmed_execution(self, execution_result: ExecutionResult | None) -> bool:
        """Return exchange confirmation state through an explicit boundary."""

        return self._is_exchange_confirmed_execution(execution_result)

    def is_exit_progress_execution(self, execution_result: ExecutionResult | None) -> bool:
        """Return exit-progress state through an explicit execution boundary."""

        return self._is_exit_progress_execution(execution_result)

    def result_has_no_exchange_position(self, execution_result: ExecutionResult) -> bool:
        """Detect no-position exchange results through an explicit boundary."""

        return self._result_has_no_exchange_position(execution_result)

    def increment_trade_count(self) -> None:
        """Increment runtime trade count through an explicit execution boundary."""

        self._trade_count += 1

    async def persist_position_from_execution(
        self,
        model_name: str,
        decision: DecisionOutput,
        execution_result: ExecutionResult,
        model_mode: str,
    ) -> None:
        """Persist position changes through an explicit execution boundary."""

        await self._persist_position_from_execution(
            model_name,
            decision,
            execution_result,
            model_mode,
        )

    async def rebalance_position_protection_after_exit(
        self,
        executor: Any,
        decision: DecisionOutput,
    ) -> dict[str, Any]:
        """Resize OKX-native protection through the single integrity owner."""

        return await rebalance_position_protection_after_exit(executor, decision)

    def apply_execution_to_open_positions(
        self,
        open_positions: list[dict[str, Any]],
        model_name: str,
        decision: DecisionOutput,
        execution_result: ExecutionResult,
    ) -> None:
        """Apply execution to in-memory open positions through an explicit boundary."""

        self._apply_execution_to_open_positions(
            open_positions,
            model_name,
            decision,
            execution_result,
        )

    async def mark_decision_executed(self, decision_id: int, price: float) -> None:
        """Mark a decision as executed through an explicit execution boundary."""

        await self._mark_decision_executed(decision_id, price)

    async def persist_account_update(
        self,
        model_name: str,
        decision_model_name: str,
        execution_result: ExecutionResult,
    ) -> None:
        """Persist account update through an explicit execution boundary."""

        try:
            await self.account_accounting_service.persist_account_update(
                model_name,
                decision_model_name,
                execution_result,
            )
        finally:
            self._invalidate_okx_balance_snapshot_cache_for_model(decision_model_name or model_name)

    async def get_account_balance(self, model_name: str) -> float:
        """Return account balance through an explicit execution boundary."""

        return await self.account_accounting_service.account_balance(model_name)

    async def execution_allocation_state(self, mode: str) -> dict[str, Any]:
        """Return execution allocation and PnL state through an explicit boundary."""

        return await self.execution_allocation_service.calculate(mode)

    async def mark_decision_outcome(
        self,
        decision_id: int,
        outcome: str,
        pnl_pct: float,
    ) -> None:
        """Mark decision outcome through an explicit execution boundary."""

        await self._mark_decision_outcome(decision_id, outcome, pnl_pct)

    def execution_agent_skills(
        self,
        *,
        decision: DecisionOutput,
        model_mode: str,
        override_balance: float | None,
    ) -> list[Any]:
        """Return execution Agent/Skills through an explicit boundary."""

        return self.agent_skills.execution_skills(
            decision=decision,
            model_mode=model_mode,
            override_balance=override_balance,
        )

    def attach_execution_agent_skills(
        self,
        decision: DecisionOutput,
        *,
        phase: str,
        skills: list[Any],
        note: str,
    ) -> None:
        """Attach execution Agent/Skills through an explicit boundary."""

        self.agent_skills.attach(
            decision,
            phase=phase,
            skills=skills,
            note=note,
        )

    def execution_agent_skill_block_reason(
        self,
        skills: list[Any],
        *,
        for_entry: bool,
    ) -> str | None:
        """Return execution Agent/Skills block reason through an explicit boundary."""

        return self.agent_skills.block_reason(skills, for_entry=for_entry)

    async def reconcile_positions_for_execution(self, reason: str) -> None:
        """Reconcile positions through an explicit execution-service boundary."""

        await self.okx_sync_service.reconcile_positions(reason)

    async def open_positions_context_for_execution(self) -> list[dict[str, Any]]:
        """Return open-position context through an explicit execution boundary."""

        await self.okx_sync_service.reconcile_positions(
            "execution open positions context refresh",
            timeout_seconds=self.round_start_reconcile_timeout_seconds(),
            lock_wait_seconds=0.1,
            record_timeout_error=False,
        )
        return await self.okx_sync_service.get_open_positions_context()

    def has_matching_local_exit_position(
        self,
        positions: list[dict[str, Any]],
        model_name: str,
        decision: DecisionOutput,
    ) -> bool:
        """Check local exit-position availability through an explicit boundary."""

        return self.exit_policy.has_matching_position(positions, model_name, decision)

    async def has_matching_exchange_exit_position_for_execution(
        self,
        model_name: str,
        decision: DecisionOutput,
    ) -> bool | None:
        """Check exchange exit-position availability through an explicit boundary."""

        return await self.okx_sync_service.has_matching_exchange_exit_position(
            model_name,
            decision,
        )

    def record_executed_trade_notional(self, amount: float) -> None:
        """Record executed notional in the risk circuit breaker boundary."""

        self.risk_engine.circuit_breaker.record_trade(amount)

    async def _local_ai_tools_context(
        self,
        fv: Any,
        ml_signal_context: dict[str, Any] | None = None,
        open_positions: list[dict[str, Any]] | None = None,
        include_exit_advice: bool = False,
    ) -> dict[str, Any]:
        try:
            return await self.local_ai_tools.enrich_with_context(
                fv,
                ml_signal=ml_signal_context,
                open_positions=open_positions,
                include_exit_advice=include_exit_advice,
            )
        except Exception as exc:
            error_text = safe_error_text(exc, limit=180)
            logger.debug(
                "local AI tools enrichment failed",
                symbol=getattr(fv, "symbol", None),
                error=error_text,
            )
            return {
                "enabled": bool(settings.local_ai_tools_enabled),
                "status": "error",
                "error": error_text,
            }

    async def _local_ml_signal_context(
        self,
        features: Any,
        *,
        lock_wait_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Run CPU-bound local ML inference without starving the event loop."""

        lock = getattr(self, "_local_ml_inference_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._local_ml_inference_lock = lock
        acquired = False
        try:
            if lock_wait_seconds is None:
                await lock.acquire()
            else:
                wait_seconds = max(float(lock_wait_seconds or 0.0), 0.0)
                if wait_seconds <= 0.0:
                    raise TimeoutError
                await asyncio.wait_for(lock.acquire(), timeout=wait_seconds)
            acquired = True
            prediction = await asyncio.to_thread(self.ml_signal_service.predict, features)
            return self._bind_current_model_strategy_blueprint(prediction)
        except TimeoutError:
            logger.warning(
                "local ML inference queue exceeded market context budget",
                symbol=getattr(features, "symbol", None),
                lock_wait_seconds=round(max(float(lock_wait_seconds or 0.0), 0.0), 3),
            )
            return self._bind_current_model_strategy_blueprint(
                {
                    "available": False,
                    "status": "analysis_budget_deferred",
                    "reason": "local_ml_inference_queue_busy",
                    "production_permission": False,
                }
            )
        except Exception as exc:
            error_text = safe_error_text(exc, limit=180)
            logger.warning(
                "local ML inference failed without blocking other analysis sources",
                symbol=getattr(features, "symbol", None),
                error=error_text,
            )
            return self._bind_current_model_strategy_blueprint(
                {
                    "available": False,
                    "status": "inference_unavailable",
                    "reason": "local_ml_inference_failed",
                    "error": error_text,
                    "production_permission": False,
                }
            )
        finally:
            if acquired:
                lock.release()

    def _bind_current_model_strategy_blueprint(
        self,
        signal: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Keep artifact direction authority when one symbol inference is unavailable."""

        payload = dict(signal) if isinstance(signal, dict) else {}
        model_service = getattr(self, "ml_signal_service", None)
        blueprint_provider = getattr(model_service, "strategy_blueprint", None)
        embedded = self._safe_dict(payload.get("strategy_blueprint"))
        error_text = ""
        if not callable(blueprint_provider):
            error_text = "strategy_blueprint_provider_unavailable"
            blueprint = {}
        else:
            try:
                resolved = blueprint_provider()
                blueprint = dict(resolved) if isinstance(resolved, dict) else {}
            except Exception as exc:
                error_text = safe_error_text(exc, limit=180)
                logger.warning(
                    "current model strategy blueprint resolution failed",
                    error=error_text,
                )
                blueprint = {}

        if not blueprint:
            blueprint = {
                "version": "runtime-authority-fail-closed-v1",
                "source": "ml_signal_service_current_artifact",
                "authority_available": False,
                "paper_execution_eligible": False,
                "live_execution_permission": False,
                "eligible_sides": [],
                "blocking_reasons": ["model_strategy_blueprint_authority_unavailable"],
            }

        payload["strategy_blueprint"] = blueprint
        payload["strategy_blueprint_binding"] = {
            "source": "ml_signal_service.strategy_blueprint",
            "authority_available": blueprint.get("authority_available") is not False,
            "embedded_model_version": embedded.get("model_version"),
            "bound_model_version": blueprint.get("model_version"),
            "embedded_blueprint_replaced": bool(embedded and embedded != blueprint),
            "resolution_error": error_text,
        }
        return payload

    def _entry_direction_competition_policy(self) -> EntryDirectionCompetitionPolicy:
        policy = getattr(self, "entry_direction_competition", None)
        if policy is not None:
            return policy
        return EntryDirectionCompetitionPolicy()

    def _direction_competition_context(
        self,
        fv: Any,
        ml_signal_context: dict[str, Any] | None,
        local_ai_tools_context: dict[str, Any] | None,
        market_regime: dict[str, Any] | None,
        strategy_mode: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Build a long-vs-short evidence summary for AI and entry ranking."""
        return self._entry_direction_competition_policy().context(
            fv,
            ml_signal_context,
            local_ai_tools_context,
            market_regime,
            strategy_mode,
        )

    def _entry_candidate_evidence_policy(self) -> EntryCandidateEvidencePolicy:
        policy = getattr(self, "entry_candidate_evidence", None)
        if policy is not None:
            return policy
        return EntryCandidateEvidencePolicy(
            model_name=ENSEMBLE_TRADER_NAME,
            score_candidate=self.entry_policy.score_candidate,
            feature_opportunity_score=self._feature_opportunity_score,
        )

    def _entry_candidate_queue_policy(self) -> EntryCandidateQueuePolicy:
        policy = getattr(self, "entry_candidate_queue", None)
        if policy is not None:
            return policy
        return EntryCandidateQueuePolicy(
            score_candidate=self.entry_policy.score_candidate,
            wait_sort_reason=self.entry_policy.wait_sort_reason,
        )

    def _entry_candidate_filter_policy(self) -> EntryCandidateFilterPolicy:
        policy = getattr(self, "entry_candidate_filter", None)
        if policy is not None:
            return policy
        return EntryCandidateFilterPolicy(
            gate_reason=self._entry_gate_reason_with_market_boundary,
            market_regime_reason=self.entry_market_regime.reason,
            capacity_reason=self.entry_capacity.reason,
            reserve_capacity=self.entry_capacity.reserve_slot,
        )

    def _ai_entry_candidate_evidence(
        self,
        fv: Any,
        strategy: dict[str, Any] | None,
        ml_signal_context: dict[str, Any] | None,
        local_ai_tools_context: dict[str, Any] | None,
        direction_competition_context: dict[str, Any] | None,
        memory_feedback: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a pre-AI evidence pack for long/short candidate quality."""
        return self._entry_candidate_evidence_policy().build(
            fv,
            strategy,
            ml_signal_context,
            local_ai_tools_context,
            direction_competition_context,
            memory_feedback,
        )

    async def _memory_context_with_vector_feedback(
        self,
        symbol: str,
        *,
        action: str = "",
    ) -> dict[str, Any]:
        """Return expert memory plus optional zvec/json vector-memory soft evidence."""

        vector_result: dict[str, Any] = {}
        if bool(settings.vector_memory_enabled):
            vector_result = self._cached_vector_memory_context(symbol, action)
        context = self._cached_expert_memory_context(symbol)
        if not bool(settings.vector_memory_enabled):
            return context
        await asyncio.sleep(0)
        vector_result = self._cached_vector_memory_context(symbol, action)
        hits = vector_result.get("hits") if isinstance(vector_result, dict) else []
        memory_feedback = (
            dict(context.get("memory_feedback"))
            if isinstance(context.get("memory_feedback"), dict)
            else {}
        )
        memory_feedback["vector_memory"] = {
            "enabled": (
                bool(vector_result.get("enabled")) if isinstance(vector_result, dict) else True
            ),
            "status": (
                str(vector_result.get("status") or "unknown")
                if isinstance(vector_result, dict)
                else "error"
            ),
            "matched_count": len(hits) if isinstance(hits, list) else 0,
            "hits": hits[:3] if isinstance(hits, list) else [],
            "is_hard_gate": False,
            "policy": "三期相似样本只作为软证据调节和解释，不作为硬拦截。",
        }
        context["memory_feedback"] = memory_feedback
        context["vector_memory_feedback"] = memory_feedback["vector_memory"]
        return context

    def _empty_expert_memory_context(self, *, cache_status: str) -> dict[str, Any]:
        policy = getattr(self.expert_memory_service, "memory_feedback_policy", None)
        feedback = policy.build([]) if policy is not None else {}
        return {
            "expert_memories": {},
            "expert_memories_flat": [],
            "memory_feedback": feedback,
            "expert_memory_context_cache": {
                "status": cache_status,
                "ttl_seconds": EXPERT_MEMORY_CONTEXT_CACHE_TTL_SECONDS,
            },
        }

    def _cached_expert_memory_context(self, symbol: str) -> dict[str, Any]:
        """Return cached prompt memories while refreshing them off the analysis path."""

        normalized = self._normalize_position_symbol(symbol) or str(symbol or "")
        now = datetime.now(UTC)
        cache = getattr(self, "_expert_memory_context_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._expert_memory_context_cache = cache
        cached = cache.get(normalized)
        cached_payload: dict[str, Any] = {}
        age_seconds = float("inf")
        if isinstance(cached, dict):
            cached_at = cached.get("cached_at")
            age_seconds = (
                max((now - cached_at).total_seconds(), 0.0)
                if isinstance(cached_at, datetime)
                else float("inf")
            )
            cached_payload = self._safe_dict(cached.get("payload"))
            if age_seconds <= EXPERT_MEMORY_CONTEXT_CACHE_TTL_SECONDS:
                return {
                    **cached_payload,
                    "expert_memory_context_cache": {
                        "status": "hit",
                        "age_seconds": round(age_seconds, 3),
                        "ttl_seconds": EXPERT_MEMORY_CONTEXT_CACHE_TTL_SECONDS,
                    },
                }

        tasks = getattr(self, "_expert_memory_context_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._expert_memory_context_tasks = tasks
        task = tasks.get(normalized)
        if task is None or task.done():
            task = asyncio.create_task(self._refresh_expert_memory_context(normalized, symbol))
            tasks[normalized] = task

        if cached_payload:
            return {
                **cached_payload,
                "expert_memory_context_cache": {
                    "status": "stale_refreshing",
                    "age_seconds": round(age_seconds, 3),
                    "ttl_seconds": EXPERT_MEMORY_CONTEXT_CACHE_TTL_SECONDS,
                },
            }
        return self._empty_expert_memory_context(cache_status="warming")

    async def _refresh_expert_memory_context(self, key: str, symbol: str) -> None:
        try:
            semaphore = getattr(self, "_expert_memory_context_refresh_semaphore", None)
            if not isinstance(semaphore, asyncio.Semaphore):
                semaphore = asyncio.Semaphore(EXPERT_MEMORY_CONTEXT_REFRESH_CONCURRENCY)
                self._expert_memory_context_refresh_semaphore = semaphore
            async with semaphore:
                payload = await self.expert_memory_service.context(symbol)
            if not isinstance(payload, dict):
                payload = self._empty_expert_memory_context(cache_status="invalid_result")
            cache = getattr(self, "_expert_memory_context_cache", None)
            if not isinstance(cache, dict):
                cache = {}
                self._expert_memory_context_cache = cache
            cache[key] = {
                "cached_at": datetime.now(UTC),
                "payload": payload,
            }
            while len(cache) > EXPERT_MEMORY_CONTEXT_CACHE_LIMIT:
                cache.pop(next(iter(cache)))
        except Exception as exc:
            logger.warning(
                "expert memory context background refresh failed",
                symbol=symbol,
                error=safe_error_text(exc, limit=180),
            )
        finally:
            tasks = getattr(self, "_expert_memory_context_tasks", None)
            if isinstance(tasks, dict) and tasks.get(key) is asyncio.current_task():
                tasks.pop(key, None)

    def _vector_memory_context_key(self, symbol: str, action: str) -> str:
        normalized_symbol = self._normalize_position_symbol(symbol) or str(symbol or "")
        return f"{normalized_symbol}|{str(action or '').strip().lower()}"

    def _cached_vector_memory_context(
        self,
        symbol: str,
        action: str = "",
    ) -> dict[str, Any]:
        """Return fresh soft evidence or queue one non-blocking refresh."""

        key = self._vector_memory_context_key(symbol, action)
        now = datetime.now(UTC)
        cache = getattr(self, "_vector_memory_context_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._vector_memory_context_cache = cache
        cached = cache.get(key)
        if isinstance(cached, dict):
            cached_at = cached.get("cached_at")
            age_seconds = (
                max((now - cached_at).total_seconds(), 0.0)
                if isinstance(cached_at, datetime)
                else float("inf")
            )
            if age_seconds <= VECTOR_MEMORY_CONTEXT_CACHE_TTL_SECONDS:
                payload = self._safe_dict(cached.get("payload"))
                return {
                    **payload,
                    "context_cache": {
                        "status": "hit",
                        "age_seconds": round(age_seconds, 3),
                        "ttl_seconds": VECTOR_MEMORY_CONTEXT_CACHE_TTL_SECONDS,
                    },
                }
            cache.pop(key, None)

        tasks = getattr(self, "_vector_memory_context_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._vector_memory_context_tasks = tasks
        task = tasks.get(key)
        if task is None or task.done():
            task = asyncio.create_task(self._refresh_vector_memory_context(key, symbol, action))
            tasks[key] = task
        return {
            "enabled": True,
            "status": "background_refresh",
            "hits": [],
            "context_cache": {
                "status": "warming",
                "ttl_seconds": VECTOR_MEMORY_CONTEXT_CACHE_TTL_SECONDS,
            },
        }

    async def _refresh_vector_memory_context(
        self,
        key: str,
        symbol: str,
        action: str,
    ) -> None:
        try:
            try:
                result = await get_vector_memory_service().search(
                    f"{symbol} {action} 开仓 亏损 盈利 复盘 三期相似样本",
                    top_k=6,
                    symbol=symbol,
                )
                payload = (
                    result
                    if isinstance(result, dict)
                    else {
                        "enabled": True,
                        "status": "error",
                        "error": "vector_memory_result_invalid",
                        "hits": [],
                    }
                )
            except Exception as exc:
                payload = {
                    "enabled": True,
                    "status": "error",
                    "error": safe_error_text(exc, limit=180),
                    "hits": [],
                }
            cache = getattr(self, "_vector_memory_context_cache", None)
            if not isinstance(cache, dict):
                cache = {}
                self._vector_memory_context_cache = cache
            cache[key] = {
                "cached_at": datetime.now(UTC),
                "payload": payload,
            }
            while len(cache) > VECTOR_MEMORY_CONTEXT_CACHE_LIMIT:
                cache.pop(next(iter(cache)))
        finally:
            tasks = getattr(self, "_vector_memory_context_tasks", None)
            if isinstance(tasks, dict) and tasks.get(key) is asyncio.current_task():
                tasks.pop(key, None)

    def _is_valid_feature_vector(self, fv: Any) -> bool:
        """Only send market snapshots with usable price data to AI models."""
        try:
            price = float(getattr(fv, "current_price", 0) or 0)
            close = float(getattr(fv, "close", 0) or 0)
            bid = float(getattr(fv, "bid", 0) or 0)
            ask = float(getattr(fv, "ask", 0) or 0)
        except (TypeError, ValueError):
            return False
        return max(price, close, bid, ask) > 0

    @staticmethod
    def _callable_accepts_keyword(callback: Any, keyword: str) -> bool:
        try:
            parameters = inspect.signature(callback).parameters
        except (TypeError, ValueError):
            return True
        return any(
            param.kind == inspect.Parameter.VAR_KEYWORD or name == keyword
            for name, param in parameters.items()
        )

    async def _get_feature_vector_snapshot(
        self,
        symbol: str,
        *,
        wait_for_sentiment: bool = True,
        block_on_remote_ticker: bool = True,
        block_on_remote_indicators: bool = True,
        block_on_remote_derivatives: bool = True,
        allow_cached_indicator_build: bool = True,
        allow_indicator_background_refresh: bool = True,
        allow_derivatives_background_refresh: bool = True,
        require_funding: bool = False,
        prioritize_indicator_build: bool = False,
        prioritize_native_market_data: bool = False,
        require_authoritative_snapshot: bool = False,
    ) -> Any:
        """Read a feature vector while preserving compatibility with older test doubles."""

        getter = self.data_service.get_feature_vector
        try:
            parameters = inspect.signature(getter).parameters
            accepts_var_kwargs = any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()
            )
            accepts_options = "wait_for_sentiment" in parameters or accepts_var_kwargs
            accepts_ticker_option = "block_on_remote_ticker" in parameters or accepts_var_kwargs
            accepts_indicator_option = (
                "block_on_remote_indicators" in parameters or accepts_var_kwargs
            )
            accepts_derivatives_option = (
                "block_on_remote_derivatives" in parameters or accepts_var_kwargs
            )
            accepts_cached_indicator_build_option = (
                "allow_cached_indicator_build" in parameters or accepts_var_kwargs
            )
            accepts_indicator_background_refresh_option = (
                "allow_indicator_background_refresh" in parameters or accepts_var_kwargs
            )
            accepts_derivatives_background_refresh_option = (
                "allow_derivatives_background_refresh" in parameters or accepts_var_kwargs
            )
            accepts_funding_requirement_option = (
                "require_funding" in parameters or accepts_var_kwargs
            )
            accepts_indicator_priority_option = (
                "prioritize_indicator_build" in parameters or accepts_var_kwargs
            )
            accepts_native_market_priority_option = (
                "prioritize_native_market_data" in parameters or accepts_var_kwargs
            )
            accepts_authoritative_snapshot_option = (
                "require_authoritative_snapshot" in parameters or accepts_var_kwargs
            )
        except (TypeError, ValueError):
            accepts_options = True
            accepts_ticker_option = True
            accepts_indicator_option = True
            accepts_derivatives_option = True
            accepts_cached_indicator_build_option = True
            accepts_indicator_background_refresh_option = True
            accepts_derivatives_background_refresh_option = True
            accepts_funding_requirement_option = True
            accepts_indicator_priority_option = True
            accepts_native_market_priority_option = True
            accepts_authoritative_snapshot_option = True

        kwargs: dict[str, Any] = {}
        if accepts_options:
            kwargs["wait_for_sentiment"] = wait_for_sentiment
        if accepts_ticker_option:
            kwargs["block_on_remote_ticker"] = block_on_remote_ticker
        if accepts_indicator_option:
            kwargs["block_on_remote_indicators"] = block_on_remote_indicators
        if accepts_derivatives_option:
            kwargs["block_on_remote_derivatives"] = block_on_remote_derivatives
        if accepts_cached_indicator_build_option:
            kwargs["allow_cached_indicator_build"] = allow_cached_indicator_build
        if accepts_indicator_background_refresh_option:
            kwargs["allow_indicator_background_refresh"] = allow_indicator_background_refresh
        if accepts_derivatives_background_refresh_option:
            kwargs["allow_derivatives_background_refresh"] = allow_derivatives_background_refresh
        if accepts_funding_requirement_option:
            kwargs["require_funding"] = require_funding
        if accepts_indicator_priority_option:
            kwargs["prioritize_indicator_build"] = prioritize_indicator_build
        if accepts_native_market_priority_option and prioritize_native_market_data:
            kwargs["prioritize_native_market_data"] = True
        if accepts_authoritative_snapshot_option and require_authoritative_snapshot:
            kwargs["require_authoritative_snapshot"] = True
        if kwargs:
            return await getter(symbol, **kwargs)
        return await getter(symbol)

    @staticmethod
    def _market_feature_fetch_options(
        *,
        run_market_analysis: bool,
        run_position_analysis: bool,
    ) -> dict[str, bool]:
        """Build bounded feature-source options for one market discovery fetch."""

        market_only = bool(run_market_analysis and not run_position_analysis)
        return {
            # Position review consumes the fresh websocket cache and the
            # authoritative position snapshot. Derivatives are refreshed in a
            # bounded background queue so a portfolio-wide review cannot turn
            # serialized OKX public routes into one timeout per position. Final
            # entry analysis still owns the blocking REST fallback when cached
            # market facts are invalid.
            "block_on_remote_ticker": False,
            "block_on_remote_indicators": False,
            "block_on_remote_derivatives": False,
            # Cached K-lines and background refreshes are local/read-only. They
            # keep the ranker from seeing an empty candidate pool while the
            # final AI/entry gates still require complete current evidence.
            "allow_cached_indicator_build": True,
            "allow_indicator_background_refresh": not market_only,
            # Market-only discovery consumes orderbook/mark-price facts during
            # the final quality gate. Keep their bounded two-worker refresh
            # alive even when the foreground scan is cache-only; otherwise a
            # cold or expired derivatives cache can keep every candidate at
            # zero depth indefinitely.
            "allow_derivatives_background_refresh": True,
            "require_funding": bool(run_position_analysis and not run_market_analysis),
        }

    def _runtime_state(self, scope: str | None = None) -> _AnalysisRuntimeState:
        resolved_scope = scope or _analysis_scope_context.get() or "full"
        if resolved_scope not in self._analysis_runtime:
            resolved_scope = "full"
        return self._analysis_runtime[resolved_scope]

    @staticmethod
    def _stage_duration_event(
        *,
        stage: str,
        started_at: datetime | None,
        finished_at: datetime,
    ) -> dict[str, Any] | None:
        if not stage or started_at is None:
            return None
        duration = max((finished_at - started_at).total_seconds(), 0.0)
        return {
            "stage": stage,
            "duration_seconds": round(duration, 3),
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
        }

    @staticmethod
    def _recent_stage_durations(state: _AnalysisRuntimeState) -> list[dict[str, Any]]:
        rows = getattr(state, "recent_stage_durations", None)
        return list(rows[-24:]) if isinstance(rows, list) else []

    def _stage_durations_for_scope(self, scope: str) -> list[dict[str, Any]]:
        runtime = getattr(self, "_analysis_runtime", None)
        if not isinstance(runtime, dict):
            return []
        state = runtime.get(scope)
        if not isinstance(state, _AnalysisRuntimeState):
            return []
        return self._recent_stage_durations(state)

    def _start_runtime_round(self, scope: str, started_at: datetime) -> None:
        # Isolated training is already restricted to one low-priority worker.
        # Let it cross analysis rounds so a normal market tick cannot starve
        # training. Service shutdown still cancels the scheduler task, whose
        # subprocess boundary performs kill/wait cleanup.
        state = self._runtime_state(scope)
        state.current_stage = "starting"
        state.current_stage_started_at = started_at
        state.recent_stage_durations.clear()
        state.last_started_at = started_at
        state.last_finished_at = None
        state.last_error = None
        self._last_round_started_at = started_at
        self._last_round_finished_at = None
        self._last_round_error = None
        if scope == "market":
            # Observation-only permissions are scoped to one market round;
            # never leak a prior ranking pass into a later execution decision.
            analysis_only_symbols = getattr(self, "_market_analysis_only_symbols", None)
            if not isinstance(analysis_only_symbols, set):
                analysis_only_symbols = set()
                self._market_analysis_only_symbols = analysis_only_symbols
            analysis_only_symbols.clear()
            self._last_market_round_started_at = started_at
            self._last_market_round_finished_at = None
        elif scope == "position":
            self._last_position_round_started_at = started_at
            self._last_position_round_finished_at = None

    def _finish_runtime_round(self, scope: str, finished_at: datetime, *, ok: bool) -> None:
        state = self._runtime_state(scope)
        event = self._stage_duration_event(
            stage=state.current_stage,
            started_at=state.current_stage_started_at,
            finished_at=finished_at,
        )
        if event is not None:
            state.recent_stage_durations.append(event)
            del state.recent_stage_durations[:-24]
        state.last_finished_at = finished_at
        state.current_stage = "idle" if ok else "error"
        state.current_stage_started_at = finished_at
        if ok:
            state.last_error = None
        if scope == "market":
            self._last_market_round_finished_at = finished_at
        elif scope == "position":
            self._last_position_round_finished_at = finished_at
        active_states = [
            item
            for item_scope, item in self._analysis_runtime.items()
            if item_scope in {"market", "position"} and item.active
        ]
        if active_states:
            newest = max(
                active_states,
                key=lambda item: item.last_started_at or datetime.min.replace(tzinfo=UTC),
            )
            self._last_round_started_at = newest.last_started_at
            self._last_round_finished_at = None
            self._current_stage = newest.current_stage
        else:
            self._last_round_finished_at = finished_at
            self._current_stage = "idle" if ok else "error"
        if ok and not any(
            item.last_error
            for item_scope, item in self._analysis_runtime.items()
            if item_scope in {"market", "position", "full"}
        ):
            self._last_round_error = None

    def _set_loop_stage(
        self,
        stage: str,
        error: str | None = None,
        *,
        scope: str | None = None,
        heartbeat: bool = True,
    ) -> None:
        resolved_scope = scope or _analysis_scope_context.get() or "full"
        state = self._runtime_state(resolved_scope)
        now = datetime.now(UTC)
        if state.current_stage != stage:
            event = self._stage_duration_event(
                stage=state.current_stage,
                started_at=state.current_stage_started_at,
                finished_at=now,
            )
            if event is not None:
                state.recent_stage_durations.append(event)
                del state.recent_stage_durations[:-24]
        state.current_stage = stage
        state.current_stage_started_at = now
        if error is not None:
            state.last_error = str(error)[:300]
            if resolved_scope == "full":
                self._last_round_error = state.last_error
        self._current_stage = stage
        if heartbeat:
            self._write_runtime_heartbeat()

    def _write_runtime_heartbeat(self) -> None:
        """Persist a lightweight status heartbeat for split dashboard deployments."""
        try:
            settings.refresh_runtime_env()
            now = datetime.now(UTC)
            uptime = (
                int((now - self._start_time).total_seconds()) if self._start_time is not None else 0
            )
            market_state = self._runtime_state("market")
            position_state = self._runtime_state("position")
            active_scoped_states = [
                state for state in (market_state, position_state) if state.active
            ]
            round_active = bool(active_scoped_states) or (
                self._last_round_started_at is not None
                and (
                    self._last_round_finished_at is None
                    or self._last_round_finished_at < self._last_round_started_at
                )
            )
            current_state = (
                max(
                    active_scoped_states,
                    key=lambda state: state.last_started_at or datetime.min.replace(tzinfo=UTC),
                )
                if active_scoped_states
                else self._runtime_state(_analysis_scope_context.get())
            )
            last_round_error = (
                market_state.last_error or position_state.last_error or self._last_round_error
            )
            okx_authoritative_sync = self._okx_authoritative_sync_status_payload(now)
            data_service = getattr(self, "data_service", None)
            ws_client = getattr(data_service, "ws_client", None)
            ws_stats_reader = getattr(ws_client, "get_stats", None)
            ws_stats = self._safe_dict(ws_stats_reader()) if callable(ws_stats_reader) else {}
            data_service_runtime = {}
            if data_service is not None:
                for key, attr in (
                    ("ticker_cache", "_ticker_cache"),
                    ("kline_cache", "_kline_cache"),
                    ("indicator_snapshot_cache", "_indicator_snapshot_cache"),
                    ("derivatives_cache", "_derivatives_cache"),
                    ("ticker_persist_tasks", "_ticker_persist_tasks"),
                    ("kline_fetch_tasks", "_kline_fetch_tasks"),
                    ("kline_background_refresh_tasks", "_kline_background_refresh_tasks"),
                    ("indicator_snapshot_tasks", "_indicator_snapshot_tasks"),
                ):
                    value = getattr(data_service, attr, None)
                    try:
                        data_service_runtime[key] = len(value) if value is not None else 0
                    except TypeError:
                        data_service_runtime[key] = 0
                data_service_runtime["ticker_persist_dropped_count"] = int(
                    getattr(data_service, "_ticker_persist_dropped_count", 0) or 0
                )
                diagnostics_reader = getattr(
                    data_service,
                    "_native_derivatives_cache_diagnostics_snapshot",
                    None,
                )
                if callable(diagnostics_reader):
                    try:
                        data_service_runtime["native_derivatives_cache_diagnostics"] = (
                            diagnostics_reader(limit=32)
                        )
                    except Exception:
                        data_service_runtime["native_derivatives_cache_diagnostics"] = []
            process_memory = {}
            try:
                with Path("/proc/self/status").open(encoding="utf-8") as status_file:
                    for line in status_file:
                        if line.startswith(("VmRSS:", "VmHWM:", "Threads:")):
                            parts = line.split()
                            if len(parts) >= 2:
                                process_memory[parts[0].rstrip(":").lower()] = int(parts[1])
            except (OSError, ValueError):
                pass
            try:
                process_memory["asyncio_tasks"] = len(asyncio.all_tasks())
            except RuntimeError:
                pass
            payload = {
                "running": bool(self._running),
                "mode": mode_manager.mode.value,
                "paused": mode_manager.is_paused,
                "started_at": self._start_time.isoformat() if self._start_time else None,
                "heartbeat_at": now.isoformat(),
                "last_heartbeat_at": now.isoformat(),
                "uptime_seconds": uptime,
                "decision_interval": settings.decision_interval_seconds,
                "market_loop_interval_seconds": round(self.market_loop_interval_seconds(), 3),
                "position_loop_interval_seconds": round(self.position_loop_interval_seconds(), 3),
                "market_round_time_budget_seconds": round(
                    self.market_round_time_budget_seconds(), 3
                ),
                "market_configured_symbol_limit": settings.auto_scan_symbol_limit,
                "market_configured_symbol_limit_is_batch_size": False,
                "market_batch_policy": (
                    "position_first_parallel_loops; actual market batch is dynamic"
                ),
                "market_analysis_watchdog_seconds": int(self.market_round_watchdog_seconds()),
                "position_analysis_watchdog_seconds": int(self.position_round_watchdog_seconds()),
                "current_stage": current_state.current_stage,
                "round_active": round_active,
                "market_current_stage": market_state.current_stage,
                "market_round_active": market_state.active,
                "market_last_error": market_state.last_error,
                "position_current_stage": position_state.current_stage,
                "position_round_active": position_state.active,
                "position_last_error": position_state.last_error,
                "market_stage_durations": self._recent_stage_durations(market_state),
                "position_stage_durations": self._recent_stage_durations(position_state),
                "last_position_price_refresh_diagnostics": self._safe_dict(
                    getattr(self, "_last_position_price_refresh_diagnostics", {})
                ),
                "last_round_started_at": (
                    self._last_round_started_at.isoformat() if self._last_round_started_at else None
                ),
                "last_round_finished_at": (
                    self._last_round_finished_at.isoformat()
                    if self._last_round_finished_at
                    else None
                ),
                "last_market_round_started_at": (
                    market_state.last_started_at.isoformat()
                    if market_state.last_started_at
                    else None
                ),
                "last_market_round_finished_at": (
                    market_state.last_finished_at.isoformat()
                    if market_state.last_finished_at
                    else None
                ),
                "last_position_round_started_at": (
                    position_state.last_started_at.isoformat()
                    if position_state.last_started_at
                    else None
                ),
                "last_position_round_finished_at": (
                    position_state.last_finished_at.isoformat()
                    if position_state.last_finished_at
                    else None
                ),
                "last_round_error": last_round_error,
                "last_market_candidate_funnel": self._safe_dict(
                    getattr(self, "_last_market_candidate_funnel", {})
                ),
                "last_market_round_summary": self._safe_dict(
                    getattr(self, "_last_market_round_summary", {})
                ),
                "market_analysis_deferred": self._market_defer_snapshot(),
                "market_entry_pipeline": self._market_entry_pipeline_snapshot(),
                "ws_stats": ws_stats,
                "process_memory": process_memory,
                "data_service_runtime": data_service_runtime,
                "okx_authoritative_sync": okx_authoritative_sync,
                "shadow_backtest_maintenance": self._shadow_backtest_maintenance_status(),
                "stale_entry_maintenance": self._stale_entry_candidate_maintenance_status(),
            }
            path = settings.data_dir / "trading_runtime_status.json"
            tmp_path = path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(path)
        except Exception as exc:
            logger.debug("failed to write trading runtime heartbeat", error=safe_error_text(exc))

    async def _reconcile_exchange_positions_with_timeout(
        self,
        context: str,
        timeout_seconds: float = 25.0,
    ) -> list[dict]:
        try:

            async def _locked_reconcile() -> list[dict]:
                async with self._exchange_reconcile_lock:
                    return await self.reconcile_exchange_positions()

            return await asyncio.wait_for(_locked_reconcile(), timeout=timeout_seconds)
        except TimeoutError:
            reason = (
                f"exchange position reconciliation timed out during {context}; "
                "continuing with local position state"
            )
            self.record_round_error(reason)
            logger.warning(reason)
            return []

    async def _fresh_feature_vector_for_analysis(self, symbol: str, fallback: Any = None) -> Any:
        """Refresh the exact symbol right before AI analysis.

        The initial batch fetch is useful for ranking, but queued symbols can
        become stale while earlier symbols are analyzed. This keeps executable
        signals tied to a recent market snapshot. If the authoritative refresh
        misses its bounded deadline, a complete prewarmed snapshot remains a
        valid read-only analysis input; the execution boundary performs its own
        immediate OKX refresh before any order is submitted.
        """

        def funding_ready(candidate: Any) -> bool:
            """Return whether funding values carry a valid observed/received clock."""

            if candidate is None or getattr(candidate, "funding_data_available", False) is not True:
                return False
            try:
                funding_rate = float(getattr(candidate, "funding_rate", None))
            except (TypeError, ValueError):
                return False
            if not math.isfinite(funding_rate):
                return False
            try:
                interval_minutes = float(getattr(candidate, "funding_interval_minutes", 0) or 0)
                if not math.isfinite(interval_minutes) or interval_minutes <= 0:
                    return False
            except (TypeError, ValueError):
                return False
            if not getattr(candidate, "next_funding_time", None):
                return False
            next_funding_at = availability_timestamp(
                getattr(candidate, "funding_time", None)
                or getattr(candidate, "next_funding_time", None)
            )
            observed_at = availability_timestamp(
                getattr(candidate, "funding_rate_observed_at", None)
            )
            received_at = availability_timestamp(
                getattr(candidate, "funding_rate_received_at", None)
            )
            now = datetime.now(UTC)
            return bool(
                next_funding_at is not None
                and next_funding_at > now
                and observed_at is not None
                and received_at is not None
                and observed_at < next_funding_at
                and observed_at <= received_at <= now
                and (now - observed_at).total_seconds() <= max(interval_minutes * 2.0, 30.0) * 60.0
            )

        def native_path_refresh_required(issue: Any) -> bool:
            """Do not let a cache-only snapshot become a training-time clock."""

            if issue is None or str(getattr(issue, "code", "")) != "native_market_fact_invalid":
                return False
            details = getattr(issue, "details", None)
            details = details if isinstance(details, dict) else {}
            reason_codes = str(details.get("market_fact_reason_codes") or "")
            return any(
                token in reason_codes
                for token in (
                    "recent_one_minute_price_path_missing",
                    "recent_one_minute_price_path_incomplete",
                    "observed_price_outside_recent_native_path",
                    "executable_quote_sources_not_reconciled",
                    "stale_market_fact",
                )
            )

        def indicator_snapshot_quality_blocked(candidate: Any) -> bool:
            """Require a current technical snapshot before analysis proceeds."""

            if candidate is None:
                return False
            return getattr(candidate, "indicator_snapshot_available", None) is False or bool(
                getattr(candidate, "indicator_snapshot_stale", False)
            )

        def validated(candidate: Any, *, source: str) -> tuple[Any | None, Any | None]:
            if not self._is_valid_feature_vector(candidate):
                return None, None
            quality_policy = getattr(self, "entry_market_data_quality", None)
            quality_issue = (
                quality_policy.observation_issue(candidate, stage_label="AI observation")
                if quality_policy is not None
                else None
            )
            observation_blocker_callback = getattr(
                quality_policy,
                "observation_blocker",
                None,
            )
            observation_blocker = (
                observation_blocker_callback(candidate, stage_label="AI observation")
                if callable(observation_blocker_callback)
                else None
            )
            if observation_blocker is not None:
                return None, quality_issue
            # Market observation and executable entry deliberately have
            # different contracts. A priced snapshot may be analyzed when
            # funding or native execution provenance is incomplete, but it is
            # explicitly observation-only and remains ineligible for training
            # promotion or order submission. The final entry boundary still
            # requires the complete fee/funding/native quote contract.
            try:
                reasons: list[str] = []
                if quality_issue is not None:
                    quality_code = str(getattr(quality_issue, "code", "market_data_quality"))
                    reasons.append(quality_code)
                    issue_payload = (
                        quality_issue.as_dict()
                        if hasattr(quality_issue, "as_dict")
                        else {"code": quality_code}
                    )
                    candidate.market_data_quality = issue_payload
                if not funding_ready(candidate):
                    reasons.append("funding_evidence_unavailable")
                    candidate.funding_evidence_unavailable = True
                if reasons:
                    candidate.market_data_observation_only = True
                    candidate.market_data_observation_reasons = list(dict.fromkeys(reasons))
                    candidate.training_quality_reason = ";".join(
                        f"market_data_quality:{reason}"
                        if reason != "funding_evidence_unavailable"
                        else reason
                        for reason in candidate.market_data_observation_reasons
                    )
            except (AttributeError, TypeError):
                pass
            if candidate is not None:
                return candidate, quality_issue
            quality_details = getattr(quality_issue, "details", None)
            quality_details = quality_details if isinstance(quality_details, dict) else {}
            log_method = logger.info if source == "fresh_local_market_cache" else logger.warning
            log_method(
                (
                    "local market fact is incomplete; waiting for authoritative refresh"
                    if source == "fresh_local_market_cache"
                    else "fresh feature vector failed entry market data quality; deferring symbol"
                ),
                symbol=symbol,
                source=source,
                diagnostic_code=getattr(quality_issue, "code", "market_data_quality"),
                diagnostic_reason_codes=str(quality_details.get("market_fact_reason_codes") or ""),
                diagnostic_details=quality_details,
            )
            return None, quality_issue

        try:
            fallback_candidate, fallback_quality_issue = validated(
                fallback,
                source="prewarmed_fallback",
            )
        except Exception as exc:
            logger.debug(
                "prewarmed fallback validation failed",
                symbol=symbol,
                error=safe_error_text(exc),
            )
            fallback_candidate, fallback_quality_issue = None, None
        quality_policy = getattr(self, "entry_market_data_quality", None)
        fallback_usable = bool(
            fallback_candidate is not None
            and (quality_policy is not None or funding_ready(fallback_candidate))
        )
        fallback_requires_native_path = native_path_refresh_required(fallback_quality_issue)
        fallback_indicator_blocked = indicator_snapshot_quality_blocked(fallback_candidate)

        # A priced fallback with an execution-only quality issue is already a
        # valid observation snapshot. Do not spend the entire market-round
        # budget waiting for mark/path reconciliation that the final order
        # boundary will perform again. This is the key separation between
        # observation throughput and executable-entry validation.
        if (
            fallback_usable
            and not fallback_requires_native_path
            and not fallback_indicator_blocked
            and funding_ready(fallback_candidate)
            and quality_policy is not None
        ):
            observation_blocker_callback = getattr(
                quality_policy,
                "observation_blocker",
                None,
            )
            if callable(observation_blocker_callback) and (
                observation_blocker_callback(
                    fallback_candidate,
                    stage_label="AI observation",
                )
                is not None
            ):
                fallback_usable = False
        if (
            fallback_usable
            and not fallback_requires_native_path
            and not fallback_indicator_blocked
            and funding_ready(fallback_candidate)
            and quality_policy is not None
        ):
            try:
                fallback_candidate.feature_refresh_fallback_used = True
                fallback_candidate.feature_refresh_fallback_reason = (
                    "observation_only_quality_issue"
                    if fallback_quality_issue is not None
                    else "observation_only_funding_gap"
                )
            except (AttributeError, TypeError):
                pass
            logger.info(
                "using prewarmed snapshot for observation-only analysis",
                symbol=symbol,
                diagnostic_code=(
                    getattr(fallback_quality_issue, "code", "funding_evidence_unavailable")
                    if fallback_quality_issue is not None or not funding_ready(fallback_candidate)
                    else None
                ),
                execution_refresh_required=True,
            )
            return fallback_candidate

        def use_fallback(reason: str) -> Any | None:
            if not fallback_usable or fallback_indicator_blocked:
                return None
            try:
                fallback_candidate.feature_refresh_fallback_used = True
                fallback_candidate.feature_refresh_fallback_reason = reason
            except (AttributeError, TypeError) as exc:
                logger.debug(
                    "could not annotate prewarmed feature fallback",
                    symbol=symbol,
                    error=safe_error_text(exc),
                )
            logger.warning(
                "using complete prewarmed feature snapshot after bounded refresh failure",
                symbol=symbol,
                feature_refresh_fallback_used=True,
                feature_refresh_fallback_reason=reason,
            )
            return fallback_candidate

        local_quality_issue: Any | None = None
        local_candidate: Any | None = None
        try:
            local_candidate = await asyncio.wait_for(
                self._get_feature_vector_snapshot(
                    symbol,
                    wait_for_sentiment=False,
                    block_on_remote_ticker=False,
                    block_on_remote_indicators=False,
                    block_on_remote_derivatives=False,
                    allow_cached_indicator_build=True,
                    allow_indicator_background_refresh=False,
                    allow_derivatives_background_refresh=False,
                    require_funding=False,
                    prioritize_indicator_build=True,
                ),
                timeout=MARKET_PREWARMED_FEATURE_REFRESH_TIMEOUT_SECONDS,
            )
            cached, local_quality_issue = validated(
                local_candidate,
                source="fresh_local_market_cache",
            )
            local_requires_native_path = native_path_refresh_required(local_quality_issue)
            local_indicator_blocked = indicator_snapshot_quality_blocked(cached)
            if (
                cached is not None
                and not local_requires_native_path
                and not local_indicator_blocked
                and funding_ready(cached)
            ):
                return cached
            if cached is not None:
                logger.info(
                    "fresh local feature cache lacks capture-time native path; trying remote refresh",
                    symbol=symbol,
                )
        except TimeoutError:
            logger.info(
                "fresh local feature cache timed out; trying remote refresh",
                symbol=symbol,
            )
        except Exception as exc:
            logger.info(
                "fresh local feature cache failed; trying remote refresh",
                symbol=symbol,
                error=safe_error_text(exc),
            )

        refresh_native_market_only = bool(
            local_quality_issue is not None
            and getattr(local_quality_issue, "code", "") == "native_market_fact_invalid"
            and bool(getattr(local_candidate, "indicator_snapshot_available", False))
        )
        refresh_source = (
            "blocking_native_market_refresh"
            if refresh_native_market_only
            else "blocking_remote_market_refresh"
        )
        try:
            fresh = await asyncio.wait_for(
                self._get_feature_vector_snapshot(
                    symbol,
                    wait_for_sentiment=False,
                    block_on_remote_ticker=True,
                    block_on_remote_indicators=not refresh_native_market_only,
                    block_on_remote_derivatives=True,
                    allow_cached_indicator_build=refresh_native_market_only,
                    allow_indicator_background_refresh=False,
                    allow_derivatives_background_refresh=False,
                    require_funding=True,
                    prioritize_indicator_build=True,
                    prioritize_native_market_data=True,
                    require_authoritative_snapshot=True,
                ),
                timeout=MARKET_FINAL_FEATURE_REFRESH_TIMEOUT_SECONDS,
            )
            fresh, _fresh_quality_issue = validated(fresh, source=refresh_source)
            fresh_indicator_blocked = indicator_snapshot_quality_blocked(fresh)
            if fresh is not None and not fresh_indicator_blocked:
                return fresh
            logger.warning("fresh feature vector invalid; deferring symbol", symbol=symbol)
        except TimeoutError:
            logger.warning(
                "fresh feature vector refresh timed out; using fallback when complete",
                symbol=symbol,
            )
            fallback_result = use_fallback("authoritative_refresh_timeout")
            if fallback_result is not None:
                return fallback_result
        except Exception as e:
            logger.warning(
                "fresh feature vector refresh failed; using fallback when complete",
                symbol=symbol,
                error=safe_error_text(e),
            )
            fallback_result = use_fallback("authoritative_refresh_error")
            if fallback_result is not None:
                return fallback_result
        fallback_result = use_fallback("authoritative_refresh_invalid")
        if fallback_result is not None:
            return fallback_result
        return None

    async def _prewarm_market_candidate_indicators(
        self,
        symbols: list[str],
        *,
        background: bool = False,
    ) -> dict[str, Any]:
        """Give the final shortlist priority access to complete indicator snapshots.

        Background work must not inherit the live-round deadline. Otherwise a
        busy but healthy indicator build is reported as a round failure and
        the same candidates are retried on every round.
        """

        requested = self.entry_symbol_universe.dedupe_symbols(symbols)
        if not requested:
            return {
                "status": "skipped",
                "requested_count": 0,
                "available_count": 0,
                "unavailable_symbols": [],
            }
        warmer = getattr(self.data_service, "prewarm_indicator_snapshots", None)
        if not callable(warmer):
            return {
                "status": "unsupported",
                "requested_count": len(requested),
                "available_count": 0,
                "unavailable_symbols": requested,
            }

        loop = asyncio.get_running_loop()
        started = loop.time()
        timeout_seconds = max(float(MARKET_INDICATOR_PREWARM_TIMEOUT_SECONDS), 0.5)
        if background:
            timeout_seconds = max(
                timeout_seconds,
                MARKET_BACKGROUND_INDICATOR_PREWARM_TIMEOUT_SECONDS,
            )
        outer_timeout_seconds = (
            max(timeout_seconds * max(len(requested), 1) + 5.0, 30.0)
            if background
            else timeout_seconds + 0.5
        )
        try:
            try:
                parameters = inspect.signature(warmer).parameters
                accepts_timeout = "timeout_seconds" in parameters or any(
                    param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()
                )
            except (TypeError, ValueError):
                accepts_timeout = True
            kwargs = {"timeout_seconds": timeout_seconds} if accepts_timeout else {}
            result = await asyncio.wait_for(
                warmer(requested, **kwargs),
                timeout=outer_timeout_seconds,
            )
            diagnostics = self._safe_dict(result)
            diagnostics.setdefault("status", "ok")
            diagnostics.setdefault("requested_count", len(requested))
        except TimeoutError:
            diagnostics = {
                "status": "timeout",
                "requested_count": len(requested),
                "available_count": 0,
                "unavailable_symbols": requested,
                "timeout_seconds": timeout_seconds,
                "background": background,
            }
            logger.warning(
                (
                    "background market candidate indicator prewarm exceeded retry budget"
                    if background
                    else "market candidate indicator prewarm exceeded round budget"
                ),
                symbol_count=len(requested),
                timeout_seconds=outer_timeout_seconds,
            )
        except Exception as exc:
            diagnostics = {
                "status": "error",
                "requested_count": len(requested),
                "available_count": 0,
                "unavailable_symbols": requested,
                "error": safe_error_text(exc),
            }
            logger.warning(
                "market candidate indicator prewarm failed",
                symbol_count=len(requested),
                error=safe_error_text(exc),
            )
        diagnostics["duration_seconds"] = round(max(loop.time() - started, 0.0), 6)
        diagnostics["is_entry_permission"] = False
        diagnostics["changes_trading_thresholds"] = False
        return diagnostics

    def _queue_market_candidate_indicator_prewarm(
        self,
        symbols: list[str],
        *,
        priority_symbols: list[str] | None = None,
    ) -> dict[str, Any]:
        """Queue shortlist indicator work outside the latency-sensitive market round."""

        requested = self.entry_symbol_universe.dedupe_symbols(symbols)
        now = datetime.now(UTC)
        deferred_by_backoff: list[str] = []
        ready_requested: list[str] = []
        normalize_symbol = getattr(
            self, "_normalize_position_symbol", lambda value: str(value or "")
        )
        backoff = getattr(self, "_market_indicator_prewarm_backoff", {})
        if not isinstance(backoff, dict):
            backoff = {}
            self._market_indicator_prewarm_backoff = backoff
        for symbol in requested:
            key = normalize_symbol(symbol)
            state = backoff.get(key) if key else None
            next_allowed = state.get("next_allowed_at") if isinstance(state, dict) else None
            if isinstance(next_allowed, datetime) and now < next_allowed:
                deferred_by_backoff.append(symbol)
            else:
                ready_requested.append(symbol)
        existing = list(getattr(self, "_market_indicator_prewarm_queue", []) or [])
        priority_keys = {
            normalize_symbol(symbol)
            for symbol in priority_symbols or []
            if normalize_symbol(symbol)
        }
        priority_requested = [
            symbol for symbol in ready_requested if normalize_symbol(symbol) in priority_keys
        ]
        ordinary_requested = [
            symbol for symbol in ready_requested if normalize_symbol(symbol) not in priority_keys
        ]
        queued = self.entry_symbol_universe.dedupe_symbols(
            [*priority_requested, *existing, *ordinary_requested]
        )[:MARKET_BACKGROUND_PREWARM_QUEUE_LIMIT]
        self._market_indicator_prewarm_queue = queued
        task = getattr(self, "_market_indicator_prewarm_task", None)
        if queued and (task is None or task.done()):
            self._market_indicator_prewarm_task = asyncio.create_task(
                self._market_indicator_prewarm_worker()
            )
        last = self._safe_dict(getattr(self, "_market_indicator_prewarm_last_diagnostics", None))
        return {
            "status": "queued" if requested else "skipped",
            "requested_count": len(requested),
            "backoff_deferred_count": len(deferred_by_backoff),
            "backoff_deferred_symbols": deferred_by_backoff[:20],
            "queued_count": len(queued),
            "worker_active": bool(
                self._market_indicator_prewarm_task
                and not self._market_indicator_prewarm_task.done()
            ),
            "last_completed_batch": last,
            "is_entry_permission": False,
            "changes_trading_thresholds": False,
        }

    @staticmethod
    def _market_indicator_prewarm_symbols(
        feature_vectors: dict[str, Any],
    ) -> list[str]:
        return [
            symbol
            for symbol, feature in (feature_vectors or {}).items()
            if TradingService._market_indicator_snapshot_needs_prewarm(feature)
        ]

    @staticmethod
    def _market_indicator_snapshot_needs_prewarm(feature: Any) -> bool:
        """Treat fallback/partial indicator markers as hydration work."""

        if not bool(getattr(feature, "indicator_snapshot_available", False)):
            return True
        if bool(getattr(feature, "indicator_snapshot_stale", False)):
            return True
        quality = str(getattr(feature, "indicator_snapshot_quality", "") or "").strip().lower()
        reason = str(getattr(feature, "indicator_snapshot_reason", "") or "").strip().lower()
        if quality and quality != "full":
            return True
        if reason and reason != "recent_complete_klines":
            return True
        return False

    @staticmethod
    def _market_coverage_priority_prewarm_symbols(
        coverage_priority_symbols: list[str],
        prewarm_symbols: list[str],
        *,
        limit: int = MARKET_COVERAGE_PRIORITY_PREWARM_MAX_SYMBOLS,
    ) -> list[str]:
        """Return only due symbols that still need indicator hydration."""

        pending = {str(symbol) for symbol in prewarm_symbols}
        selected: list[str] = []
        for symbol in coverage_priority_symbols:
            normalized = str(symbol)
            if normalized not in pending or normalized in selected:
                continue
            selected.append(normalized)
            if len(selected) >= max(int(limit), 0):
                break
        return selected

    def _prioritize_market_indicator_prewarm_symbols(
        self,
        symbols: list[str],
        *,
        feature_vectors: dict[str, Any],
    ) -> list[str]:
        """Put overdue coverage ahead of ordinary indicator hydration work."""

        requested = self.entry_symbol_universe.dedupe_symbols(symbols)
        if len(requested) <= 1:
            return requested
        by_key = {
            self._normalize_position_symbol(symbol): symbol
            for symbol in requested
            if self._normalize_position_symbol(symbol)
        }
        selection_policy = self._market_analysis_selector_policy()
        due_symbols = selection_policy.coverage_priority_symbols(
            feature_vectors,
            now=datetime.now(UTC),
        )
        ordered_keys: list[str] = []
        for symbol in due_symbols:
            key = self._normalize_position_symbol(symbol)
            if key and key in by_key and key not in ordered_keys:
                ordered_keys.append(key)
        tracker = getattr(self, "market_analysis_defer_tracker", None)
        if tracker is not None:
            for symbol in tracker.ordered_symbols():
                key = self._normalize_position_symbol(symbol)
                if key and key in by_key and key not in ordered_keys:
                    ordered_keys.append(key)
        prioritized = [by_key[key] for key in ordered_keys]
        ordered_key_set = set(ordered_keys)
        prioritized.extend(
            symbol
            for symbol in requested
            if self._normalize_position_symbol(symbol) not in ordered_key_set
        )
        return prioritized

    def _defer_unselected_market_candidates(
        self,
        selectable_market_vectors: dict[str, Any],
        *,
        selected_keys: set[str],
        cooldown_excluded_keys: set[str],
    ) -> dict[str, list[str]]:
        """Keep indicator hydration failures distinct from shortlist capacity."""

        unready_symbols: list[str] = []
        capacity_symbols: list[str] = []
        for symbol, feature in selectable_market_vectors.items():
            key = self._normalize_position_symbol(symbol)
            if not key or key in selected_keys or key in cooldown_excluded_keys:
                continue
            if not MarketAnalysisSelectionPolicy._analysis_snapshot_ready(feature):
                unready_symbols.append(symbol)
            else:
                capacity_symbols.append(symbol)
        tracker = self._market_defer_tracker()
        tracker.defer_many(unready_symbols, "indicator_hydration_unavailable")
        tracker.defer_many(capacity_symbols, "shortlist_capacity")
        return {
            "indicator_hydration_unavailable": unready_symbols,
            "shortlist_capacity": capacity_symbols,
        }

    async def _market_indicator_prewarm_worker(self) -> None:
        """Drain rolling prewarm work with bounded pacing and failure backoff."""

        try:
            while self._market_indicator_prewarm_queue:
                now = datetime.now(UTC)
                backoff = getattr(self, "_market_indicator_prewarm_backoff", {})
                ready: list[str] = []
                next_retry_at: datetime | None = None
                retained: list[str] = []
                normalize_symbol = getattr(
                    self, "_normalize_position_symbol", lambda value: str(value or "")
                )
                for symbol in self._market_indicator_prewarm_queue:
                    key = normalize_symbol(symbol)
                    state = backoff.get(key) if isinstance(backoff, dict) else None
                    retry_at = state.get("next_allowed_at") if isinstance(state, dict) else None
                    if isinstance(retry_at, datetime) and now < retry_at:
                        retained.append(symbol)
                        if next_retry_at is None or retry_at < next_retry_at:
                            next_retry_at = retry_at
                    else:
                        ready.append(symbol)
                if not ready:
                    self._market_indicator_prewarm_queue = retained
                    if next_retry_at is not None:
                        await asyncio.sleep(
                            min(
                                max((next_retry_at - now).total_seconds(), 0.05),
                                MARKET_BACKGROUND_PREWARM_INTER_BATCH_SECONDS * 4,
                            )
                        )
                    continue
                batch = ready[:MARKET_BACKGROUND_PREWARM_BATCH_SIZE]
                selected = set(batch)
                self._market_indicator_prewarm_queue = [
                    symbol
                    for symbol in self._market_indicator_prewarm_queue
                    if symbol not in selected
                ]
                diagnostics = await self._prewarm_market_candidate_indicators(
                    batch,
                    background=True,
                )
                diagnostics["background"] = True
                diagnostics["remaining_queue_count"] = len(self._market_indicator_prewarm_queue)
                unavailable_symbols = [
                    str(item.get("symbol") if isinstance(item, dict) else item)
                    for item in diagnostics.get("unavailable_symbols") or []
                ]
                unavailable = {
                    normalize_symbol(symbol)
                    for symbol in unavailable_symbols
                    if normalize_symbol(symbol)
                }
                status = str(diagnostics.get("status") or "").lower()
                now_finished = datetime.now(UTC)
                for symbol in batch:
                    key = normalize_symbol(symbol)
                    if key not in unavailable:
                        if key:
                            backoff.pop(key, None)
                        continue
                    previous = backoff.get(key, {}) if key else {}
                    failure_count = int(previous.get("failure_count", 0) or 0) + 1
                    delay = min(
                        MARKET_BACKGROUND_PREWARM_FAILURE_BACKOFF_MAX_SECONDS,
                        MARKET_BACKGROUND_PREWARM_FAILURE_BACKOFF_BASE_SECONDS
                        * (2 ** min(failure_count - 1, 4)),
                    )
                    if key:
                        backoff[key] = {
                            "failure_count": failure_count,
                            "last_failure_at": now_finished,
                            "last_reason": status or "unavailable",
                            "next_allowed_at": now_finished + timedelta(seconds=delay),
                        }
                    if symbol not in self._market_indicator_prewarm_queue:
                        self._market_indicator_prewarm_queue.append(symbol)
                if isinstance(backoff, dict):
                    self._market_indicator_prewarm_backoff = backoff
                diagnostics["failed_symbols"] = sorted(
                    symbol for symbol in batch if normalize_symbol(symbol) in unavailable
                )
                diagnostics["backoff_count"] = len(backoff) if isinstance(backoff, dict) else 0
                self._market_indicator_prewarm_last_diagnostics = diagnostics
                await asyncio.sleep(MARKET_BACKGROUND_PREWARM_INTER_BATCH_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._market_indicator_prewarm_last_diagnostics = {
                "status": "error",
                "background": True,
                "error": safe_error_text(exc),
                "remaining_queue_count": len(
                    getattr(self, "_market_indicator_prewarm_queue", []) or []
                ),
            }
            logger.warning(
                "background market indicator prewarm failed",
                error=safe_error_text(exc),
            )

    async def _hydrate_prewarmed_market_candidates(
        self,
        feature_vectors: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Rebuild shortlisted vectors from the prewarmed indicator cache."""

        if not feature_vectors:
            return {}, {
                "status": "skipped",
                "requested_count": 0,
                "hydrated_count": 0,
                "unavailable_symbols": [],
            }
        timeout_seconds = max(
            float(MARKET_PREWARMED_FEATURE_REFRESH_TIMEOUT_SECONDS),
            0.5,
        )
        concurrency = min(
            max(1, int(AUTO_SCAN_FEATURE_FETCH_CONCURRENCY)),
            4,
        )
        semaphore = asyncio.Semaphore(concurrency)

        async def hydrate(symbol: str) -> tuple[str, Any | None, str, str]:
            existing = feature_vectors.get(symbol)

            def observation_snapshot(candidate: Any, reason: str) -> Any | None:
                """Keep a priced snapshot visible without making it executable."""

                if not self._is_valid_feature_vector(candidate):
                    return None
                try:
                    reasons = [
                        str(item).strip()
                        for item in (
                            getattr(candidate, "market_data_observation_reasons", None) or []
                        )
                        if str(item).strip()
                    ]
                    normalized_reason = str(reason or "indicator_snapshot_unavailable").strip()
                    if normalized_reason and normalized_reason not in reasons:
                        reasons.append(normalized_reason)
                    candidate.market_data_observation_only = True
                    candidate.market_data_observation_reasons = reasons
                    candidate.training_quality_reason = ";".join(
                        f"market_data_quality:{item}" for item in reasons
                    )
                    candidate.indicator_hydration_pending = True
                except (AttributeError, TypeError):
                    return None
                return candidate

            def existing_full_snapshot() -> Any | None:
                if self._is_valid_feature_vector(existing) and bool(
                    getattr(existing, "indicator_snapshot_available", False)
                ):
                    return existing
                return None

            def existing_observation_snapshot(reason: str) -> Any | None:
                return observation_snapshot(existing, reason)

            # Re-read the local feature cache once before falling back. The
            # background prewarm may have finished after the initial market
            # fetch; returning its earlier unavailable vector here would miss
            # the ready snapshot for this entire analysis round.
            async with semaphore:
                try:
                    refreshed = await asyncio.wait_for(
                        self._get_feature_vector_snapshot(
                            symbol,
                            wait_for_sentiment=False,
                            block_on_remote_ticker=False,
                            block_on_remote_indicators=False,
                            block_on_remote_derivatives=False,
                            allow_cached_indicator_build=True,
                            allow_indicator_background_refresh=False,
                            allow_derivatives_background_refresh=False,
                            prioritize_indicator_build=True,
                        ),
                        timeout=timeout_seconds,
                    )
                except TimeoutError:
                    fallback = existing_full_snapshot()
                    if fallback is None:
                        fallback = existing_observation_snapshot(
                            "prewarmed_feature_refresh_timeout"
                        )
                    return (
                        symbol,
                        fallback,
                        "" if fallback is not None else "prewarmed_feature_refresh_timeout",
                        (
                            "existing_full_snapshot"
                            if fallback is not None
                            and bool(getattr(fallback, "indicator_snapshot_available", False))
                            else "observation_only_snapshot"
                            if fallback is not None
                            else "unavailable"
                        ),
                    )
                except Exception as exc:
                    logger.warning(
                        "prewarmed market candidate hydration failed",
                        symbol=symbol,
                        error=safe_error_text(exc),
                    )
                    fallback = existing_full_snapshot()
                    if fallback is None:
                        fallback = existing_observation_snapshot("prewarmed_feature_refresh_failed")
                    return (
                        symbol,
                        fallback,
                        "" if fallback is not None else "prewarmed_feature_refresh_failed",
                        (
                            "existing_full_snapshot"
                            if fallback is not None
                            and bool(getattr(fallback, "indicator_snapshot_available", False))
                            else "observation_only_snapshot"
                            if fallback is not None
                            else "unavailable"
                        ),
                    )
                if not self._is_valid_feature_vector(refreshed):
                    fallback = existing_full_snapshot()
                    if fallback is None:
                        fallback = existing_observation_snapshot("prewarmed_feature_invalid")
                    return (
                        symbol,
                        fallback,
                        "" if fallback is not None else "prewarmed_feature_invalid",
                        (
                            "existing_full_snapshot"
                            if fallback is not None
                            and bool(getattr(fallback, "indicator_snapshot_available", False))
                            else "observation_only_snapshot"
                            if fallback is not None
                            else "unavailable"
                        ),
                    )
                if not bool(getattr(refreshed, "indicator_snapshot_available", False)):
                    reason = str(
                        getattr(refreshed, "indicator_snapshot_reason", "")
                        or "indicator_snapshot_unavailable"
                    )
                    # A complete prewarmed snapshot is higher quality than a
                    # newly returned observation-only fallback. Keep it when
                    # the refresh cannot provide indicators.
                    fallback = existing_full_snapshot()
                    if fallback is not None:
                        return symbol, fallback, "", "existing_full_snapshot"
                    observation = observation_snapshot(refreshed, reason)
                    if observation is not None:
                        return symbol, observation, reason, "observation_only_snapshot"
                    return (
                        symbol,
                        None,
                        str(
                            getattr(refreshed, "indicator_snapshot_reason", "")
                            or "indicator_snapshot_unavailable"
                        ),
                        "unavailable",
                    )
                return symbol, refreshed, "", "prewarmed_indicator_cache"

        rows = await asyncio.gather(
            *(hydrate(symbol) for symbol in feature_vectors),
        )
        hydrated = {
            symbol: refreshed
            for symbol, refreshed, _reason, _source in rows
            if refreshed is not None
        }
        pending = [
            symbol
            for symbol, refreshed, reason, source in rows
            if refreshed is None and source == "background_prewarm_pending"
        ]
        observation_only = [
            symbol
            for symbol, refreshed, _reason, source in rows
            if refreshed is not None and source == "observation_only_snapshot"
        ]
        unavailable = [
            {"symbol": symbol, "reason": reason}
            for symbol, refreshed, reason, source in rows
            if refreshed is None
        ]
        analysis_unavailable_count = sum(
            source not in {"background_prewarm_pending", "observation_only_snapshot"}
            for _symbol, refreshed, _reason, source in rows
            if refreshed is None
        )
        status = (
            "partial"
            if analysis_unavailable_count and pending
            else "pending"
            if pending
            else "partial"
            if analysis_unavailable_count
            else "ok"
        )
        return hydrated, {
            "status": status,
            "requested_count": len(feature_vectors),
            "hydrated_count": len(hydrated),
            "unavailable_count": len(unavailable),
            "analysis_unavailable_count": analysis_unavailable_count,
            "unavailable_symbols": unavailable,
            "pending_count": len(pending),
            "pending_symbols": pending,
            "observation_only_count": len(observation_only),
            "observation_only_symbols": observation_only,
            "reused_existing_full_snapshot_count": sum(
                source == "existing_full_snapshot" for _symbol, _refreshed, _reason, source in rows
            ),
            "prewarmed_indicator_cache_symbols": [
                symbol
                for symbol, _refreshed, _reason, source in rows
                if source == "prewarmed_indicator_cache"
            ],
            "timeout_seconds": round(timeout_seconds, 3),
            "source": "prewarmed_indicator_cache",
            "is_entry_permission": False,
            "changes_trading_thresholds": False,
        }

    async def _fresh_feature_vector_for_price_recheck(self, symbol: str) -> Any | None:
        try:
            fresh = await asyncio.wait_for(
                self._get_feature_vector_snapshot(
                    symbol,
                    wait_for_sentiment=False,
                    block_on_remote_indicators=False,
                    block_on_remote_derivatives=True,
                    prioritize_native_market_data=True,
                    require_authoritative_snapshot=True,
                ),
                timeout=ENTRY_PRICE_RECHECK_TIMEOUT_SECONDS,
            )
            if self._is_valid_feature_vector(fresh):
                return fresh
        except TimeoutError:
            logger.warning("pre-order feature recheck timed out", symbol=symbol)
        except Exception as e:
            logger.warning(
                "pre-order feature recheck failed",
                symbol=symbol,
                error=safe_error_text(e),
            )
        return None

    def _budget_auto_scan_feature_symbols(
        self,
        fetch_symbols: list[str],
        position_scan_symbols: list[str],
        *,
        configured_limit: int,
    ) -> list[str]:
        """Limit expensive feature fetches per round while rotating the full pool."""

        self._last_auto_feature_fetch_budget_diagnostics = {}
        if not fetch_symbols:
            return []
        normalized_position = {
            self._normalize_position_symbol(symbol)
            for symbol in position_scan_symbols
            if self._normalize_position_symbol(symbol)
        }
        position_symbols = [
            symbol
            for symbol in fetch_symbols
            if self._normalize_position_symbol(symbol) in normalized_position
        ]
        market_symbols = [
            symbol
            for symbol in fetch_symbols
            if self._normalize_position_symbol(symbol) not in normalized_position
        ]
        model_mode = self._get_model_execution_mode(ENSEMBLE_TRADER_NAME)
        unavailable_count = 0
        if model_mode == "paper":
            unavailable = self._entry_unavailable_cache_for_mode(model_mode)
            eligible = [
                symbol
                for symbol in market_symbols
                if not entry_instrument_definitively_unavailable(
                    unavailable.get(self._normalize_position_symbol(symbol))
                )
            ]
            unavailable_count = len(market_symbols) - len(eligible)
            market_symbols = eligible
        target_market_budget = max(
            configured_limit,
            configured_limit * int(AUTO_SCAN_FEATURE_FETCH_POOL_MULTIPLIER),
            int(AUTO_SCAN_FEATURE_FETCH_POOL_MIN),
        )
        max_pool = max(int(AUTO_SCAN_FEATURE_FETCH_POOL_MAX), configured_limit)
        market_budget = min(len(market_symbols), target_market_budget, max_pool)
        verified_by_mode = getattr(self, "_verified_entry_symbols_by_mode", {})
        verified_by_mode = verified_by_mode if isinstance(verified_by_mode, dict) else {}
        verified_symbols = set(verified_by_mode.get(model_mode, set()) or set())
        verified_market_symbols = [
            symbol
            for symbol in market_symbols
            if self._normalize_position_symbol(symbol) in verified_symbols
        ]
        # Shortlist-capacity deferrals are eligible coverage work, not failed
        # retries. Keep them in the bounded priority half so an oversized
        # candidate pool cannot leave the same symbols overdue indefinitely;
        # the other half remains a rotating universe slice.
        deferred_symbols = self._market_defer_tracker().ordered_symbols()
        deferred_keys = {
            self._normalize_position_symbol(symbol)
            for symbol in deferred_symbols
            if self._normalize_position_symbol(symbol)
        }
        market_symbol_by_key = {
            self._normalize_position_symbol(symbol): symbol
            for symbol in market_symbols
            if self._normalize_position_symbol(symbol)
        }
        deferred_market_symbols = [
            market_symbol_by_key[key]
            for symbol in deferred_symbols
            if (key := self._normalize_position_symbol(symbol)) in deferred_keys
            and key in market_symbol_by_key
        ]
        major_symbol_keys = {
            self._normalize_position_symbol(symbol) for symbol in ALT_LONG_ALLOWED_SYMBOLS
        }
        bootstrap_major_symbols = [
            symbol
            for symbol in market_symbols
            if self._normalize_position_symbol(symbol) in major_symbol_keys
        ]
        priority_order = [*deferred_market_symbols, *verified_market_symbols]
        if model_mode == "paper":
            # Unverified retries can fill the priority half before any
            # executable symbol reaches the downstream shortlist. Keep
            # verified retries in FIFO order and leave discovery to rotation.
            priority_order.sort(
                key=lambda symbol: self._normalize_position_symbol(symbol) not in verified_symbols,
            )
        priority_market_symbols = self.entry_symbol_universe.dedupe_symbols(
            [*priority_order, *bootstrap_major_symbols]
        )
        # Deferred/verified retries are important, but cannot consume the whole
        # fetch budget.  Always reserve half of the market slots for a rotating
        # slice of the broader OKX universe.  The previous ``max(configured,
        # half)`` rule made an eight-symbol runtime cap allocate all eight slots
        # to the priority queue, so the same verified symbols were analyzed on
        # every round and the rotation cursor never had a chance to advance.
        priority_budget = market_budget if market_budget < 2 else max(1, market_budget // 2)
        priority_limit = min(
            priority_budget,
            len(priority_market_symbols),
        )
        selected_priority = priority_market_symbols[:priority_limit]
        verified_priority_count = sum(
            self._normalize_position_symbol(symbol) in verified_symbols
            for symbol in selected_priority
        )
        self._last_auto_feature_fetch_budget_diagnostics = {
            "read_only": True,
            "is_entry_gate": False,
            "total_candidates": len(fetch_symbols),
            "position_symbols": len(position_symbols),
            "market_candidates": len(market_symbols),
            "definitively_unavailable_market_symbol_count": unavailable_count,
            "configured_market_symbol_limit": int(configured_limit),
            "target_market_feature_fetch_count": int(target_market_budget),
            "max_market_feature_fetch_count": int(max_pool),
            "selected_market_feature_fetch_count": int(market_budget),
            "pool_multiplier": int(AUTO_SCAN_FEATURE_FETCH_POOL_MULTIPLIER),
            "pool_min": int(AUTO_SCAN_FEATURE_FETCH_POOL_MIN),
            "pool_max": int(AUTO_SCAN_FEATURE_FETCH_POOL_MAX),
            "verified_execution_symbol_count": len(verified_market_symbols),
            "deferred_candidate_symbol_count": len(deferred_market_symbols),
            "bootstrap_major_symbol_count": len(bootstrap_major_symbols),
            "selected_priority_symbol_count": len(selected_priority),
            "selected_verified_priority_symbol_count": verified_priority_count,
            "priority_budget": int(priority_budget),
            "rotating_symbol_reserve": max(market_budget - priority_limit, 0),
            "execution_mode": model_mode,
            "diagnostic_boundary": (
                "Feature-fetch breadth only expands discovery before rank/evidence gates; "
                "it is not entry permission, leverage, sizing, or ML readiness."
            ),
        }
        if market_budget <= 0:
            return self.entry_symbol_universe.dedupe_symbols(position_symbols)

        selected_priority_keys = {
            self._normalize_position_symbol(symbol) for symbol in selected_priority
        }
        priority_symbol_keys = {
            self._normalize_position_symbol(symbol)
            for symbol in priority_market_symbols
            if self._normalize_position_symbol(symbol)
        }
        deferred_symbol_keys = {
            self._normalize_position_symbol(symbol)
            for symbol in deferred_market_symbols
            if self._normalize_position_symbol(symbol)
        }
        # Keep unfinished retries first, then use genuinely new symbols for
        # the rotating slice. Unselected verified/major symbols are appended
        # last so they remain discoverable without starving the wider universe.
        deferred_rotation_symbols = [
            symbol
            for symbol in deferred_market_symbols
            if self._normalize_position_symbol(symbol) not in selected_priority_keys
        ]
        non_priority_rotation_symbols = [
            symbol
            for symbol in market_symbols
            if self._normalize_position_symbol(symbol) not in priority_symbol_keys
        ]
        remaining_priority_symbols = [
            symbol
            for symbol in priority_market_symbols
            if (
                self._normalize_position_symbol(symbol) not in selected_priority_keys
                and self._normalize_position_symbol(symbol) not in deferred_symbol_keys
            )
        ]
        rotating_market_symbols = self.entry_symbol_universe.dedupe_symbols(
            [
                *deferred_rotation_symbols,
                *non_priority_rotation_symbols,
                *remaining_priority_symbols,
            ]
        )
        rotating_budget = max(market_budget - len(selected_priority), 0)
        cursor = int(getattr(self, "_auto_scan_feature_cursor", 0) or 0)
        start = cursor % len(rotating_market_symbols) if rotating_market_symbols else 0
        rotated = (
            rotating_market_symbols[start:] + rotating_market_symbols[:start]
            if rotating_market_symbols
            else []
        )
        selected_market = [*selected_priority, *rotated[:rotating_budget]]
        self._auto_scan_feature_cursor = (
            (start + rotating_budget) % len(rotating_market_symbols)
            if rotating_market_symbols
            else 0
        )
        selected = self.entry_symbol_universe.dedupe_symbols([*position_symbols, *selected_market])
        logger.info(
            "auto scan feature fetch budget selected",
            total_candidates=len(fetch_symbols),
            position_symbols=len(position_symbols),
            market_candidates=len(market_symbols),
            selected=len(selected),
            market_budget=market_budget,
            execution_mode=model_mode,
            selected_verified_priority_count=verified_priority_count,
            rotating_reserve=rotating_budget,
            next_cursor=self._auto_scan_feature_cursor,
        )
        self._last_auto_feature_fetch_budget_diagnostics.update(
            {
                "selected_total_feature_fetch_count": len(selected),
                "next_cursor": int(self._auto_scan_feature_cursor),
            }
        )
        return selected

    def _auto_scan_feature_fetch_early_quorum(
        self,
        *,
        completed_valid_count: int,
        total_fetch_count: int,
        configured_limit: int,
        run_market_analysis: bool,
        run_position_analysis: bool,
        feature_fetch_budget_diagnostics: dict[str, Any] | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        configured = max(1, int(configured_limit or 0))
        total = max(0, int(total_fetch_count or 0))
        diagnostics = self._safe_dict(feature_fetch_budget_diagnostics)
        if not diagnostics:
            diagnostics = self._safe_dict(
                getattr(self, "_last_auto_feature_fetch_budget_diagnostics", None)
            )
        selected_target = int(
            diagnostics.get("selected_market_feature_fetch_count")
            or diagnostics.get("target_market_feature_fetch_count")
            or total
            or configured
        )
        breadth_target = max(configured * 2, math.ceil(max(selected_target, configured) / 3))
        quorum = min(total, max(configured, breadth_target))
        allowed_deficit = max(1, math.ceil(configured * 0.12))
        near_quorum = max(configured, quorum - allowed_deficit)
        eligible = bool(run_market_analysis and not run_position_analysis and total)
        completed = int(completed_valid_count or 0)
        exact_met = bool(eligible and completed >= quorum)
        near_quorum_met = bool(eligible and not exact_met and completed >= near_quorum)
        budget_ready_met = bool(eligible and completed >= configured)
        met = bool(exact_met or near_quorum_met or budget_ready_met)
        return met, {
            "read_only": True,
            "is_entry_gate": False,
            "eligible": eligible,
            "met": met,
            "exact_met": exact_met,
            "near_quorum_met": near_quorum_met,
            "budget_ready_met": budget_ready_met,
            "completed_valid_count": completed,
            "quorum": int(quorum),
            "near_quorum": int(near_quorum),
            "budget_ready_quorum": int(configured),
            "allowed_deficit": int(allowed_deficit),
            "total_fetch_count": int(total),
            "configured_market_symbol_limit": int(configured),
            "selected_market_feature_fetch_count": int(selected_target),
            "reason": (
                "market-only auto scan may start AI analysis after enough valid feature "
                "snapshots are available for broad ranking; slow remaining feature sources "
                "are cancelled and retried by later rotation rounds"
            ),
        }

    def _runtime_market_fetch_limit(
        self,
        configured_limit: int,
        feature_fetch_budget_diagnostics: dict[str, Any] | None = None,
    ) -> int:
        """Keep the runtime cap aligned with the already-budgeted discovery pool.

        ``_budget_auto_scan_feature_symbols`` deliberately expands the expensive
        feature-fetch pool so cooldown scheduling can rotate beyond the most
        recent symbols.  A second cap based only on ``auto_scan_symbol_limit``
        would silently discard that rotation and can leave every remaining
        candidate inside the analysis cooldown.
        """

        configured = max(1, int(configured_limit or 0))
        diagnostics = self._safe_dict(feature_fetch_budget_diagnostics)
        planned = int(
            diagnostics.get("selected_market_feature_fetch_count")
            or diagnostics.get("target_market_feature_fetch_count")
            or configured
        )
        # The budget helper already applies the configured pool max. Keep the
        # same bound here for defensive callers that construct diagnostics
        # manually or carry a stale value across rounds.
        pool_max = max(int(AUTO_SCAN_FEATURE_FETCH_POOL_MAX), configured)
        return min(max(configured, planned), pool_max)

    def _feature_opportunity_score(self, fv: Any) -> float:
        """Compatibility delegate for feature-based auto-scan opportunity score."""

        ranker = getattr(self, "entry_feature_ranker", None)
        if ranker is None:
            ranker = EntryFeatureRankerPolicy(
                suspicious_symbol_reason=self._suspicious_new_symbol_reason,
                major_symbols=frozenset(ALT_LONG_ALLOWED_SYMBOLS),
            )
        return ranker.feature_opportunity_score(fv)

    def _entry_market_regime_context_policy(self) -> EntryMarketRegimeContextPolicy:
        policy = getattr(self, "entry_market_regime_context", None)
        if policy is not None:
            return policy
        return EntryMarketRegimeContextPolicy(self._is_valid_feature_vector)

    def _market_regime_context(self, feature_vectors: dict[str, Any]) -> dict[str, Any]:
        """Predict the current market style before asking for per-symbol entries."""
        return self._entry_market_regime_context_policy().context(feature_vectors)

    def _entry_strategy_mode_context_policy(self) -> EntryStrategyModeContextPolicy:
        policy = getattr(self, "entry_strategy_mode_context", None)
        if policy is not None:
            return policy
        return EntryStrategyModeContextPolicy()

    def _dynamic_capacity_context(self) -> dict[str, Any]:
        context = getattr(self, "_current_capacity_context", None)
        if isinstance(context, dict):
            return dict(context)
        return {
            "entry_limit": None,
            "hard_limit": None,
            "open_group_count": 0,
            "available_group_slots": None,
            "reason": "position count is observation-only",
            "policy_provenance": {
                "source": "position_capacity_context_unavailable",
                "observation_window": "current_open_position_snapshot",
                "sample_count": 0,
                "generated_at": datetime.now(UTC).isoformat(),
                "strategy_version": "2026-07-12.position-count-observation.v1",
                "fallback_reason": "position_snapshot_missing",
                "production_eligible": False,
                "production_permission": False,
            },
        }

    def _dynamic_capacity_policy(self) -> DynamicPositionCapacityPolicy:
        policy = getattr(self, "dynamic_capacity", None)
        if policy is not None:
            return policy
        policy = DynamicPositionCapacityPolicy()
        self.dynamic_capacity = policy
        return policy

    def _refresh_dynamic_capacity(
        self,
        *,
        open_positions: list[dict[str, Any]],
        strategy_context: dict[str, Any],
        market_regime: dict[str, Any],
        account_equity: float,
    ) -> dict[str, Any]:
        decision = (
            self._dynamic_capacity_policy()
            .evaluate(
                open_positions=open_positions or [],
                strategy_context=strategy_context,
                market_regime=market_regime,
                account_equity=account_equity,
            )
            .as_dict()
        )
        self._current_capacity_context = decision
        strategy_context["dynamic_position_capacity"] = decision
        strategy_context["account_equity"] = account_equity
        self._current_strategy_mode_context = dict(strategy_context)
        return strategy_context

    async def _strategy_mode_context(
        self,
        mode: str,
        market_regime: dict[str, Any],
        open_positions: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Choose the trading posture automatically from PnL, regime, and side performance."""
        previous_stage = self._safe_get_strategy_context_stage()
        try:
            return await self._strategy_mode_context_impl(
                mode=mode,
                market_regime=market_regime,
                open_positions=open_positions,
            )
        finally:
            if (
                previous_stage
                and not previous_stage.startswith("strategy_context:")
                and self._safe_get_strategy_context_stage() != previous_stage
            ):
                self._safe_set_strategy_context_stage(previous_stage)

    async def _strategy_mode_context_impl(
        self,
        mode: str,
        market_regime: dict[str, Any],
        open_positions: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Choose the trading posture automatically from PnL, regime, and side performance."""
        selected_mode = "live" if mode == "live" else "paper"
        perf_timeout = self.strategy_learning_perf_timeout_seconds()
        account_timeout = self.strategy_learning_account_timeout_seconds()
        context_fetch_timings: dict[str, Any] = {}
        if open_positions is None:
            try:
                self._safe_set_strategy_context_stage("strategy_context:open_positions")
                open_positions = await self.okx_sync_service.get_open_positions_context()
            except Exception as exc:
                logger.warning(
                    "failed to refresh open positions for strategy mode context",
                    error=safe_error_text(exc),
                )
        position_exposure = self.entry_position_exposure.context(open_positions or [])
        position_group_count = self.entry_symbol_universe.open_position_group_count(
            open_positions or []
        )
        performance_values, performance_snapshot = (
            self._recent_strategy_context_performance_snapshot(selected_mode)
        )
        performance_refresh = None
        if performance_snapshot.get("status") != "fresh":
            performance_refresh = self._start_strategy_context_performance_refresh(selected_mode)
        performance_snapshot["refresh_in_flight"] = bool(
            performance_refresh is not None and not performance_refresh.done()
        )
        context_fetch_timings["performance_snapshot"] = performance_snapshot
        performance_values = performance_values or {}
        daily_state = self._safe_dict(performance_values.get("daily_perf"))
        side_perf = self._safe_dict(performance_values.get("today_side_perf"))
        side_perf_multiday = self._safe_dict(performance_values.get("multiday_side_perf"))
        symbol_side_perf = self._safe_dict(performance_values.get("symbol_side_perf"))
        model_contribution_perf = self._safe_dict(performance_values.get("model_contribution_perf"))
        continuous_weight_report = self._continuous_model_weight_report(
            mode=selected_mode,
            market_regime=market_regime,
            evidence=self._safe_dict(performance_values.get("continuous_model_weight_evidence")),
            contribution=model_contribution_perf,
            snapshot_version=int(performance_snapshot.get("version") or 0),
        )
        # Market and position analysis deliberately use cached equity. This
        # path performs no database/network read, so putting it behind the
        # shared history-I/O semaphore only creates avoidable queue timeouts.
        if _analysis_scope_context.get() in {"market", "position"}:
            equity_started = asyncio.get_running_loop().time()
            account_equity = await self._strategy_context_account_equity(selected_mode)
            context_fetch_timings["account_equity"] = {
                "duration_seconds": round(
                    max(asyncio.get_running_loop().time() - equity_started, 0.0),
                    6,
                ),
                "queue_wait_seconds": 0.0,
                "timeout_seconds": round(float(account_timeout), 6),
                "status": "cached_or_previous_context",
            }
        else:
            account_equity = await self._bounded_strategy_context_value(
                "account_equity",
                self._strategy_context_account_equity(selected_mode),
                0.0,
                account_timeout,
                context_fetch_timings,
            )
        context = self._entry_strategy_mode_context_policy().build(
            market_regime=market_regime,
            daily_state=daily_state,
            side_performance=side_perf,
            side_performance_multiday=side_perf_multiday,
            symbol_side_performance=symbol_side_perf,
            model_contribution_performance=model_contribution_perf,
            position_exposure=position_exposure,
            position_group_count=position_group_count,
            account_equity=account_equity,
            account_config=settings.get_execution_account_config(selected_mode),
        )
        context["execution_mode"] = selected_mode
        context["account_equity"] = account_equity
        context["strategy_context_performance"] = performance_snapshot
        context["execution_trade_calibration"] = self._safe_dict(
            performance_values.get("execution_trade_calibration")
        )
        # Keep risk evidence and its freshness together even on learning-cache hits.
        current_evidence = {
            "strategy_context_performance": performance_snapshot,
            "symbol_side_performance": symbol_side_perf,
            "execution_trade_calibration": context["execution_trade_calibration"],
        }
        if selected_mode == "paper":
            # A learning-cache hit may retain historical strategy metadata, but
            # it must never replace the latest execution-return evidence used
            # by paper entry guards and sizing.
            current_evidence.update(
                {
                    key: context[key]
                    for key in (
                        "side_performance",
                        "side_performance_multiday",
                        "side_quality",
                        "today_total_pnl",
                        "today_high_water_pnl",
                        "drawdown_usdt",
                        "drawdown_pressure",
                    )
                    if key in context
                }
            )
            current_evidence["paper_training_settlements"] = (
                performance_values.get("paper_training_settlements")
                if "paper_training_settlements"
                not in (performance_snapshot.get("failed_labels") or [])
                else None
            )
        context.update(current_evidence)
        if continuous_weight_report:
            context["continuous_model_weights"] = continuous_weight_report
        if _analysis_scope_context.get() == "market":
            context["account_equity_source"] = getattr(
                self,
                "_last_strategy_context_account_equity_source",
                "unknown",
            )
        context["strategy_context_runtime"] = {
            "perf_timeout_seconds": perf_timeout,
            "account_timeout_seconds": account_timeout,
            "parallel_context_fetch": False,
            "performance_snapshot_source": "background_single_flight",
            "fetch_timings": context_fetch_timings,
        }
        strategy_learning = getattr(self, "strategy_learning_service", None)
        if strategy_learning is None:
            return self._refresh_dynamic_capacity(
                open_positions=open_positions or [],
                strategy_context=context,
                market_regime=market_regime,
                account_equity=account_equity,
            )
        try:
            self._safe_set_strategy_context_stage("strategy_context:learning")
            current_scope = _analysis_scope_context.get()
            if current_scope in {"market", "position"}:
                cached_context = self._recent_strategy_learning_context(selected_mode)
                refresh_task = self._start_strategy_learning_context_refresh(
                    mode=selected_mode,
                    analysis_scope=current_scope,
                    strategy_learning=strategy_learning,
                    context=context,
                    open_positions=open_positions or [],
                )
                if cached_context:
                    cached_context.update(
                        {
                            **(
                                {
                                    "continuous_model_weights": continuous_weight_report,
                                }
                                if continuous_weight_report
                                else {}
                            ),
                            "strategy_learning_cache_status": "stale_background_refresh",
                            **current_evidence,
                            "strategy_learning_error": (
                                "市场扫描轮使用最近一次策略学习上下文，后台刷新学习结果，"
                                "不让慢学习查询阻塞开仓候选发现。"
                            ),
                            "strategy_learning_runtime_timeout_seconds": 0.0,
                        }
                    )
                    return self._refresh_dynamic_capacity(
                        open_positions=open_positions or [],
                        strategy_context=cached_context,
                        market_regime=market_regime,
                        account_equity=account_equity,
                    )
                if refresh_task.done():
                    try:
                        learned_context = refresh_task.result()
                    except Exception as exc:
                        logger.warning(
                            "market strategy learning background refresh failed before reuse",
                            error=safe_error_text(exc),
                        )
                    else:
                        refreshed_context = self._refresh_dynamic_capacity(
                            open_positions=open_positions or [],
                            strategy_context={**learned_context, **current_evidence},
                            market_regime=market_regime,
                            account_equity=account_equity,
                        )
                        refreshed_context["execution_trade_calibration"] = context[
                            "execution_trade_calibration"
                        ]
                        self._strategy_learning_context_cache_store()[selected_mode] = {
                            "created_at": datetime.now(UTC),
                            "context": self._json_safe_payload(refreshed_context),
                        }
                        return refreshed_context
                context["strategy_learning_cache_status"] = "baseline_background_refresh"
                context["strategy_learning_error"] = (
                    "市场扫描轮暂无可用策略学习缓存，已启动后台刷新，本轮使用基础策略上下文。"
                )
                context["strategy_learning_runtime_timeout_seconds"] = 0.0
                return self._refresh_dynamic_capacity(
                    open_positions=open_positions or [],
                    strategy_context=context,
                    market_regime=market_regime,
                    account_equity=account_equity,
                )
            wait_timeout = self.strategy_learning_context_wait_timeout_seconds(current_scope)
            refresh_task = self._start_strategy_learning_context_refresh(
                mode=selected_mode,
                analysis_scope=current_scope,
                strategy_learning=strategy_learning,
                context=context,
                open_positions=open_positions or [],
            )
            done, _pending = await asyncio.wait(
                {refresh_task},
                timeout=wait_timeout,
            )
            if not done:
                raise TimeoutError()
            learned_context = next(iter(done)).result()
            refreshed_context = self._refresh_dynamic_capacity(
                open_positions=open_positions or [],
                strategy_context={**learned_context, **current_evidence},
                market_regime=market_regime,
                account_equity=account_equity,
            )
            refreshed_context["execution_trade_calibration"] = context[
                "execution_trade_calibration"
            ]
            self._strategy_learning_context_cache_store()[selected_mode] = {
                "created_at": datetime.now(UTC),
                "context": self._json_safe_payload(refreshed_context),
            }
            return refreshed_context
        except TimeoutError:
            cached_context = self._recent_strategy_learning_context(selected_mode)
            if cached_context:
                cached_context.update(
                    {
                        **(
                            {
                                "continuous_model_weights": continuous_weight_report,
                            }
                            if continuous_weight_report
                            else {}
                        ),
                        "strategy_learning_cache_status": "stale_timeout",
                        **current_evidence,
                        "strategy_learning_error": (
                            "策略学习上下文超过交易轮次预算，已使用最近一次可用学习上下文，"
                            "后台继续刷新，不阻塞开仓决策。"
                        ),
                        "strategy_learning_runtime_timeout_seconds": (wait_timeout),
                    }
                )
                logger.warning(
                    "strategy learning context timed out; using cached strategy context",
                    timeout_seconds=round(wait_timeout, 3),
                )
                return self._refresh_dynamic_capacity(
                    open_positions=open_positions or [],
                    strategy_context=cached_context,
                    market_regime=market_regime,
                    account_equity=account_equity,
                )
            context["strategy_learning_cache_status"] = "baseline_timeout"
            context["strategy_learning_error"] = (
                "策略学习上下文超过交易轮次预算且暂无缓存，本轮使用基础策略上下文，"
                "不会因为学习慢查询阻塞市场扫描。"
            )
            context["strategy_learning_runtime_timeout_seconds"] = wait_timeout
            logger.warning(
                "strategy learning context timed out; using baseline strategy context",
                timeout_seconds=round(wait_timeout, 3),
            )
            return self._refresh_dynamic_capacity(
                open_positions=open_positions or [],
                strategy_context=context,
                market_regime=market_regime,
                account_equity=account_equity,
            )
        except Exception as exc:
            logger.warning(
                "strategy learning context failed; using baseline strategy context",
                error=safe_error_text(exc),
            )
            context["strategy_learning_error"] = safe_error_text(exc, limit=160)
            context["strategy_learning_cache_status"] = "baseline_error"
            return self._refresh_dynamic_capacity(
                open_positions=open_positions or [],
                strategy_context=context,
                market_regime=market_regime,
                account_equity=account_equity,
            )

    def _recent_strategy_learning_context(self, mode: str) -> dict[str, Any] | None:
        selected_mode = "live" if mode == "live" else "paper"
        entry = self._strategy_learning_context_cache_store().get(selected_mode)
        if not isinstance(entry, dict):
            return None
        created_at = entry.get("created_at")
        if not isinstance(created_at, datetime):
            return None
        max_age = float(DEFAULT_TRADING_PARAMS.strategy_learning.runtime_context_cache_ttl_seconds)
        if (datetime.now(UTC) - created_at).total_seconds() > max_age:
            return None
        context = entry.get("context")
        if not isinstance(context, dict):
            return None
        result = dict(context)
        result["execution_mode"] = selected_mode
        learning = self._safe_dict(result.get("strategy_learning"))
        result["strategy_learning"] = learning
        return result

    def _attach_strategy_learning_context(
        self,
        decision: DecisionOutput,
        strategy_mode_context: dict[str, Any] | None,
    ) -> None:
        if not isinstance(strategy_mode_context, dict):
            return
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        learning = self._safe_dict(strategy_mode_context.get("strategy_learning"))
        runtime = self._safe_dict(learning.get("runtime"))
        raw["strategy_learning_context"] = {
            "advisory_prior_only": True,
            "production_permission": False,
            "optimization_target": "maximize_authoritative_fee_after_return_rate",
            "current_production_strategy": self._safe_dict(
                strategy_mode_context.get("current_production_strategy")
                or learning.get("current_production_strategy")
            ),
            "scheduler_reason": strategy_mode_context.get("scheduler_reason"),
            "market_regime": strategy_mode_context.get("market_regime"),
            "historical_prior_context_enabled": (
                runtime.get("historical_prior_context_enabled") is True
            ),
            "strategy_learning": learning,
        }
        decision.raw_response = raw

    async def _record_strategy_learning_event(
        self,
        *,
        mode: str,
        model_name: str = ENSEMBLE_TRADER_NAME,
        symbol: str | None = None,
        decision: DecisionOutput | None = None,
        action: str | None = None,
        event_type: str,
        event_status: str = "recorded",
        reason: str | None = None,
        severity: str = "info",
        decision_id: int | None = None,
        order_id: int | None = None,
        position_id: int | None = None,
        strategy_context: dict[str, Any] | None = None,
        market_state: dict[str, Any] | None = None,
        attribution: dict[str, Any] | None = None,
        exclude_from_training: bool = False,
    ) -> None:
        service = getattr(self, "strategy_learning_service", None)
        if service is None:
            return
        raw_response = decision.raw_response if decision is not None else None
        if strategy_context is None and isinstance(raw_response, dict):
            maybe_context = raw_response.get("strategy_learning_context")
            if isinstance(maybe_context, dict):
                strategy_context = dict(maybe_context)
        event_action = action or (decision.action.value if decision is not None else None)
        event_symbol = symbol or (decision.symbol if decision is not None else None)
        try:
            await service.record_event(
                mode=mode,
                model_name=model_name,
                symbol=event_symbol,
                action=event_action,
                event_type=event_type,
                event_status=event_status,
                reason=reason,
                severity=severity,
                decision_id=decision_id,
                order_id=order_id,
                position_id=position_id,
                strategy_context=strategy_context,
                raw_response=raw_response,
                market_state=market_state,
                attribution=attribution,
                exclude_from_training=exclude_from_training,
            )
        except Exception as exc:
            logger.debug(
                "strategy learning event recording failed",
                event_type=event_type,
                symbol=event_symbol,
                error=safe_error_text(exc),
            )

    async def _strategy_learning_execution_links(
        self,
        *,
        mode: str,
        model_name: str,
        symbol: str | None,
        decision: DecisionOutput,
        decision_id: int | None,
        result: ExecutionResult | None,
    ) -> dict[str, Any]:
        """Resolve local order/position ids for strategy-learning attribution."""
        payload: dict[str, Any] = {
            "order_id": getattr(result, "order_id", None),
            "exchange_order_id": getattr(result, "exchange_order_id", None),
            "quantity": getattr(result, "quantity", None),
            "price": getattr(result, "price", None),
        }
        if result is None:
            return payload
        normalized_symbol = self._normalize_position_symbol(symbol or result.symbol)
        if not normalized_symbol:
            return payload
        try:
            async with get_read_session_ctx() as session:
                order_stmt = select(Order).where(
                    Order.model_name == model_name,
                    Order.execution_mode == mode,
                )
                exchange_order_id = str(getattr(result, "exchange_order_id", "") or "").strip()
                if exchange_order_id:
                    order_stmt = order_stmt.where(Order.exchange_order_id == exchange_order_id)
                elif decision_id is not None:
                    order_stmt = order_stmt.where(Order.decision_id == decision_id)
                else:
                    order_stmt = order_stmt.where(Order.symbol == normalized_symbol)
                order_result = await session.execute(
                    order_stmt.order_by(Order.created_at.desc()).limit(1)
                )
                order = order_result.scalar_one_or_none()
                if order is not None:
                    payload["local_order_id"] = int(order.id)
                side = "long" if decision.action in {Action.LONG, Action.CLOSE_LONG} else "short"
                position_stmt = select(Position).where(
                    Position.model_name == model_name,
                    Position.execution_mode == mode,
                    Position.symbol == normalized_symbol,
                    Position.side == side,
                )
                if decision.action in {Action.LONG, Action.SHORT}:
                    position_stmt = position_stmt.where(Position.is_open.is_(True))
                elif decision.action in {Action.CLOSE_LONG, Action.CLOSE_SHORT}:
                    position_stmt = position_stmt.where(Position.is_open.is_(False))
                position_result = await session.execute(
                    position_stmt.order_by(
                        Position.closed_at.desc().nullslast(),
                        Position.created_at.desc(),
                    ).limit(1)
                )
                position = position_result.scalar_one_or_none()
                if position is not None:
                    payload["local_position_id"] = int(position.id)
        except Exception as exc:
            logger.debug(
                "strategy learning execution link lookup failed",
                symbol=symbol,
                error=safe_error_text(exc),
            )
        return payload

    def _position_exposure_context(
        self,
        open_positions: list[dict] | None,
        staged_entry_counts: dict[str, dict] | None = None,
    ) -> dict[str, Any]:
        """Compatibility delegate for older tests/tools that inspect exposure context."""

        exposure = getattr(self, "entry_position_exposure", None)
        if exposure is None:
            exposure = EntryPositionExposurePolicy()
        return exposure.context(open_positions, staged_entry_counts)

    def _candidate_opportunity_score(
        self,
        decision: DecisionOutput,
        strategy: dict[str, Any] | None = None,
    ) -> float:
        """Delegate opportunity aggregation to the authoritative return policy."""

        scorer = getattr(self, "entry_opportunity_score", None)
        if scorer is None:
            scorer = EntryOpportunityScoringPolicy(
                normalize_symbol=self._normalize_position_symbol,
                annotate_decision_source=self._annotate_decision_source,
            )
        return scorer.score_candidate(decision, strategy)

    async def _apply_live_rules_canary_market_signal(
        self,
        decision: DecisionOutput,
        model_name: str,
        model_mode: str,
        open_positions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        """Replace live market output with the authoritative rules signal when selected."""

        if str(model_mode or "").lower() == "paper":
            return None
        gate = await self.production_trade_gate_snapshot(
            decision,
            model_name,
            model_mode,
            open_positions or [],
        )
        return apply_live_rules_canary_signal(decision, gate)

    async def _prepare_entry_for_hard_risk(
        self,
        decision: DecisionOutput,
        model_mode: str,
        open_positions: list[dict[str, Any]] | None = None,
        decision_db_id: int | None = None,
    ) -> None:
        """Generate lifecycle-specific sizing before invoking the hard risk engine."""

        if not decision.is_entry:
            return
        if str(model_mode or "").lower() != "paper":
            raw = dict(self._safe_dict(decision.raw_response))
            gate = await self.production_trade_gate_snapshot(
                decision,
                str(decision.model_name or ENSEMBLE_TRADER_NAME),
                model_mode,
                open_positions or [],
            )
            raw["production_trade_gate"] = gate
            decision.raw_response = raw
        preparation_block_reason = await self.entry_policy.prepare_dynamic_risk_contract(
            decision,
            model_mode,
            open_positions=open_positions or [],
        )
        if preparation_block_reason:
            raise RuntimeError(preparation_block_reason)
        if str(model_mode or "").lower() == "paper":
            raw = self._safe_dict(decision.raw_response)
            contract = self._safe_dict(raw.get("trade_recommendation_contract"))
            risk = self._safe_dict(contract.get("risk_adjustment"))
            status = str(risk.get("status") or "")
            if status not in {"approved", "passed"}:
                status = "prepared"
            attach_risk_adjusted_trade_recommendation(
                decision,
                status=status,
                reason="模拟盘动态仓位、杠杆和退出风险方案已生成。",
            )
        if decision_db_id is not None:
            await self._mark_decision_raw_response(
                decision_db_id,
                decision.raw_response if isinstance(decision.raw_response, dict) else {},
            )

    def _annotate_decision_source(self, decision: DecisionOutput) -> dict[str, Any]:
        raw = self._safe_dict(decision.raw_response)
        side = (
            self._entry_side_value(decision)
            if decision.is_entry
            else ("exit" if decision.is_exit else "hold")
        )
        opportunity = self._safe_dict(raw.get("opportunity_score"))
        live_ml_contract = self._safe_dict(raw.get("live_ml_profit_contract"))
        dynamic_exit = self._safe_dict(raw.get("dynamic_exit_policy"))
        primary_source = (
            "authoritative_all_cost_profit_distribution"
            if decision.is_entry
            else "position_economics_dynamic_exit"
            if decision.is_exit
            else "observation_only_hold"
        )

        raw["decision_source"] = {
            "primary_source": primary_source,
            "symbol": decision.symbol,
            "action": decision.action.value,
            "side": side,
            "expected_net_return_pct": opportunity.get("expected_net_return_pct"),
            "return_lcb_pct": opportunity.get("return_lcb_pct"),
            "live_ml_profit_eligible": live_ml_contract.get("eligible"),
            "dynamic_exit_eligible": dynamic_exit.get("eligible"),
            "expert_memory_strategy_learning_role": "observation_only",
        }
        decision.raw_response = raw
        return raw

    def _annotate_candidate_selection(
        self,
        decision: DecisionOutput,
        *,
        rank: int | None = None,
        candidate_count: int | None = None,
        selected: bool | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        raw = self._safe_dict(decision.raw_response)
        opportunity = self._safe_dict(raw.get("opportunity_score"))
        if rank is not None:
            opportunity["rank"] = int(rank)
        if candidate_count is not None:
            opportunity["candidate_count"] = int(candidate_count)
        if selected is not None:
            opportunity["selected_for_execution"] = bool(selected)
        if reason:
            opportunity["selection_reason"] = reason
        raw["opportunity_score"] = opportunity
        decision.raw_response = raw
        return self._annotate_decision_source(decision)

    def _entry_opportunity_gate_reason(self, decision: DecisionOutput) -> str | None:
        """Return only severe entry blockers.

        AI should own the trade/no-trade decision. Opportunity score, local
        models, direction competition, and contribution stats are sent to AI
        and stored as advisory evidence. At execution time they may reduce size
        or add warnings, but they should not frequently veto AI entries.
        """
        entry_policy = getattr(self, "entry_policy", None)
        if entry_policy is not None:
            return entry_policy.gate_reason(decision)
        gate = getattr(self, "entry_opportunity_gate", None)
        if gate is not None:
            scorer = getattr(self, "entry_opportunity_score", None)
            if scorer is not None and decision.is_entry:
                raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
                strategy = {}
                strategy_mode = raw.get("strategy_mode")
                if isinstance(strategy_mode, dict):
                    strategy.update(strategy_mode)
                learning_context = raw.get("strategy_learning_context")
                if isinstance(learning_context, dict):
                    strategy.update(learning_context)
                scorer.score_candidate(decision, strategy)
            return gate.safety_reason(decision)
        return EntryOpportunityGatePolicy(
            suspicious_symbol_policy=EntrySuspiciousSymbolPolicy(self._normalize_position_symbol),
        ).safety_reason(decision)

    def _market_analysis_only_entry_reason(
        self,
        decision: DecisionOutput,
        *,
        model_mode: str | None = None,
    ) -> str | None:
        """Return the hard boundary for observation-only market candidates."""

        if not getattr(decision, "is_entry", False):
            return None
        symbol = self._normalize_position_symbol(getattr(decision, "symbol", ""))
        raw = self._safe_dict(decision.raw_response)
        persisted_contract = self._safe_dict(raw.get("market_analysis_only_contract"))
        persisted_observation = bool(
            raw.get("market_analysis_only") is True
            or persisted_contract.get("selected_for_market_analysis") is True
        )
        if not persisted_observation and symbol not in {
            self._normalize_position_symbol(item)
            for item in (getattr(self, "_market_analysis_only_symbols", set()) or set())
        }:
            return None
        marker = self._market_entry_boundary_marker(raw, symbol)
        if self._market_analysis_only_can_promote(decision, model_mode=model_mode):
            raw["market_analysis_only"] = True
            raw["market_analysis_only_contract"] = {
                "selected_for_market_analysis": True,
                "entry_permission": True,
                "promoted_for_execution": True,
                "reason": "full_paper_entry_contract_passed",
                "original_reason": "ranker_analysis_only_fill",
            }
            if (marker or {}).get("state") == "analysis_only_execution_unverified":
                raw["market_analysis_only_contract"].update(
                    execution_candidate_state=marker["state"],
                    original_reason=marker["reason"],
                )
            decision.raw_response = raw
            return None
        raw["market_analysis_only"] = True
        funnel = self._safe_dict(raw.get("market_candidate_funnel"))
        blocked_contract = {
            "selected_for_market_analysis": True,
            "entry_permission": False,
            "reason": (marker or {}).get("reason") or "ranker_analysis_only_fill",
        }
        candidate_state = (marker or {}).get("state")
        if candidate_state:
            blocked_contract["execution_candidate_state"] = candidate_state
        if funnel.get("round_id"):
            blocked_contract["round_id"] = funnel["round_id"]
        raw["market_analysis_only_contract"] = blocked_contract
        decision.raw_response = raw
        return "该币种仅用于扩大市场观察覆盖，未通过交易候选质量层；分析结果不能进入开仓执行链路。"

    def _market_analysis_only_can_promote(
        self,
        decision: DecisionOutput,
        *,
        model_mode: str | None = None,
    ) -> bool:
        """Allow only a complete, already-authorized paper contract through.

        The shortlist may mark a symbol as observation-only for provenance. That
        label must not override an independently authorized normal paper entry,
        but it also must never manufacture permission from scores or signals.
        """

        if not decision.is_entry:
            return False
        raw = self._safe_dict(decision.raw_response)
        selection = self._safe_dict(raw.get("paper_trade_selection"))
        permission = self._safe_dict(raw.get("entry_permission"))
        contract = self._safe_dict(raw.get("normal_paper_trade"))
        mode = model_mode
        if mode is None:
            try:
                mode = self._get_model_execution_mode(getattr(decision, "model_name", ""))
            except (AttributeError, KeyError, TypeError, ValueError):
                return False
        normalized_mode = str(mode).lower()
        if normalized_mode != "paper":
            return False
        selected_mode = normalized_mode
        # Check current capability again before accepting a paper contract.
        unavailable_by_mode = dict(self._entry_unavailable_cache_for_mode(selected_mode))
        symbol = self._normalize_position_symbol(getattr(decision, "symbol", ""))
        marker = self._market_entry_boundary_marker(raw, symbol)
        marker_state = str((marker or {}).get("state") or "").strip()
        if marker_state == "execution_unavailable":
            return False
        if marker_state == "analysis_only_execution_unverified":
            recheck = self._safe_dict(raw.get("market_entry_instrument_recheck"))
            if (
                recheck.get("available") is not True
                or recheck.get("symbol") != symbol
                or recheck.get("mode") != selected_mode
            ):
                return False
        verified_by_mode = getattr(self, "_verified_entry_symbols_by_mode", {})
        verified_symbols = (
            verified_by_mode.get(selected_mode, set())
            if isinstance(verified_by_mode, dict)
            else set()
        )
        if symbol not in verified_symbols:
            return False
        contract_authorized = bool(
            contract.get("authorized") is True
            and permission.get("granted") is True
            and not normal_paper_entry_contract_reasons(contract)
        )
        if contract_authorized:
            # A complete paper contract is necessary but cannot substitute for
            # a positive execution-capability fact from this round or cache.
            return bool(symbol not in unavailable_by_mode)
        return bool(
            symbol not in unavailable_by_mode
            and selection.get("selected") is True
            and permission.get("granted") is True
            and not normal_paper_entry_contract_reasons(contract)
        )

    def _market_entry_boundary_marker(
        self,
        raw: dict[str, Any],
        symbol: str,
    ) -> dict[str, Any] | None:
        marker = self._market_analysis_only_marker(
            self._safe_dict(raw.get("market_candidate_funnel")),
            symbol,
        )
        contract = self._safe_dict(raw.get("market_analysis_only_contract"))
        state = contract.get("execution_candidate_state")
        reason = (
            contract.get("original_reason")
            if contract.get("promoted_for_execution") is True
            else contract.get("reason")
        )
        if (marker or {}).get("state") == "execution_unavailable":
            return marker
        if contract.get("selected_for_market_analysis") is True and (
            state == "execution_unavailable"
            or (
                state == "analysis_only_execution_unverified"
                and reason == "okx_private_entry_instrument_probe_deferred"
                and (marker or {}).get("state") != "execution_verified"
            )
        ):
            return {"state": state, "reason": reason}
        return marker

    async def _recheck_deferred_paper_entry_instrument(
        self,
        decision: DecisionOutput,
        model_mode: str,
    ) -> None:
        """Verify a deferred instrument on the execution queue for a valid paper entry."""

        if model_mode != "paper" or not decision.is_entry:
            return
        raw = self._safe_dict(decision.raw_response)
        symbol = self._normalize_position_symbol(decision.symbol)
        marker = self._market_entry_boundary_marker(raw, symbol) or {}
        if (
            marker.get("state") != "analysis_only_execution_unverified"
            or marker.get("reason") != "okx_private_entry_instrument_probe_deferred"
        ):
            return
        contract = self._safe_dict(raw.get("normal_paper_trade"))
        if (
            self._safe_dict(raw.get("entry_permission")).get("granted") is not True
            or normal_paper_entry_contract_reasons(contract)
            or self._normalize_position_symbol(contract.get("symbol")) != symbol
            or contract.get("side") != decision.action.value
        ):
            return
        generated_at = self._parse_datetime(contract.get("generated_at"))
        if generated_at is None or not 0 <= (
            datetime.now(UTC) - generated_at
        ).total_seconds() <= float(contract["valid_for_seconds"]):
            return

        cached = self._entry_unavailable_cache_for_mode(model_mode).get(symbol)
        facts = cached
        if cached is None:
            try:
                async with asyncio.timeout(MARKET_ENTRY_INSTRUMENT_RECHECK_TIMEOUT_SECONDS):
                    executor = await self._get_okx_executor_for_mode(model_mode)
                    facts = self._safe_dict(
                        await executor.entry_instrument_availability(symbol, force=True)
                    )
            except Exception as exc:
                facts = {
                    "reason": (
                        "okx_entry_instrument_recheck_timeout"
                        if isinstance(exc, TimeoutError)
                        else "okx_entry_instrument_recheck_failed"
                    ),
                }

        # Do not overwrite an exchange restriction recorded while the probe was in flight.
        restriction = self._entry_unavailable_cache_for_mode(model_mode).get(symbol)
        if restriction is not None:
            facts = restriction
        verified = (
            restriction is None
            and facts.get("available") is True
            and facts.get("demo") is True
            and facts.get("mode") == model_mode
            and self._normalize_position_symbol(facts.get("symbol")) == symbol
        )
        if verified:
            self._verified_entry_symbols_by_mode.setdefault(model_mode, set()).add(symbol)
        elif restriction is None:
            ttl = entry_instrument_unavailable_cache_ttl(facts)
            if ttl is not None:
                self._remember_unavailable_entry_symbol(
                    model_mode,
                    symbol,
                    facts,
                    ttl_seconds=ttl,
                )
        raw["market_entry_instrument_recheck"] = {
            "symbol": symbol,
            "mode": model_mode,
            "available": verified,
            "reason": (
                "okx_entry_instrument_recheck_fact_mismatch"
                if facts.get("available") is True and not verified
                else facts.get("reason") or "okx_entry_instrument_recheck_unverified"
            ),
            "source_status": (
                "cached_restriction"
                if cached is not None
                else "concurrent_restriction"
                if restriction is not None
                else "probe"
            ),
            "error_code": facts.get("error_code"),
            "source": facts.get("source"),
            "environment_compatibility_blockers": self._safe_list(
                self._safe_dict(facts.get("environment_compatibility")).get("blockers")
            ),
            "checked_at": datetime.now(UTC).isoformat(),
        }
        decision.raw_response = raw

    def _entry_gate_reason_with_market_boundary(
        self,
        decision: DecisionOutput,
        *,
        model_mode: str | None = None,
    ) -> str | None:
        """Apply the normal entry gate plus the observation-only boundary."""

        normal_reason = self.entry_policy.gate_reason(decision)
        if normal_reason:
            return normal_reason
        return self._market_analysis_only_entry_reason(
            decision,
            model_mode=model_mode,
        )

    async def _today_side_performance(self, mode: str) -> dict[str, dict[str, float]]:
        """Delegate today's long/short realized-PnL feedback to a dedicated service."""

        service = getattr(self, "daily_side_performance_service", None)
        if service is None:
            service = DailySidePerformanceService()
            self.daily_side_performance_service = service
        return await service.state(mode)

    async def _strategy_context_position_performance(self, mode: str) -> dict[str, dict[str, Any]]:
        """Load the four position-based strategy metrics from one bounded snapshot."""

        service = getattr(self, "strategy_context_performance_service", None)
        if service is None:
            service = StrategyContextPerformanceService(
                daily_performance=self.daily_performance_service,
                daily_side_performance=getattr(self, "daily_side_performance_service", None),
                symbol_side_performance=getattr(self, "symbol_side_performance_service", None),
            )
            self.strategy_context_performance_service = service
        return await service.recent(mode)

    async def _multiday_side_performance(self, mode: str) -> dict[str, dict[str, float]]:
        """Recent multi-day realized PnL split by side, for posture feedback."""
        service = getattr(self, "daily_side_performance_service", None)
        if service is None:
            service = DailySidePerformanceService()
            self.daily_side_performance_service = service
        return await service.multiday_state(mode, lookback_days=5.0)

    async def _recent_symbol_side_performance(self, mode: str) -> dict[str, dict[str, Any]]:
        """Delegate recent symbol/side realized-PnL feedback to a dedicated service."""

        service = getattr(self, "symbol_side_performance_service", None)
        if service is None:
            service = SymbolSidePerformanceService(
                normalize_symbol=self._normalize_position_symbol,
                lookback_limit=SYMBOL_SIDE_PROFILE_LOOKBACK,
                lookback_days=SYMBOL_PROFIT_PROFILE_LOOKBACK_DAYS,
            )
            self.symbol_side_performance_service = service
        return await service.recent(mode)

    async def _recent_model_contribution_performance(self, mode: str) -> dict[str, dict[str, Any]]:
        """Delegate closed-loop source performance to a dedicated service."""

        service = getattr(self, "model_contribution_performance_service", None)
        if service is None:
            service = ModelContributionPerformanceService(
                lookback_days=SYMBOL_PROFIT_PROFILE_LOOKBACK_DAYS,
            )
            self.model_contribution_performance_service = service
        return await service.recent(mode)

    async def _execution_trade_calibration(self, mode: str) -> dict[str, Any]:
        since = datetime.now(UTC) - timedelta(hours=72)
        scope = okx_credential_scope(mode)
        outcomes, stop_outcomes = await asyncio.gather(
            load_authoritative_trade_outcomes(mode=mode, since=since, limit=500, compact=True),
            load_authoritative_stop_outcomes(mode=mode, since=since, credential_scope=scope),
        )
        calibration = authoritative_execution_cost_calibration(
            outcomes,
            execution_mode=mode,
            credential_scope=scope,
            stop_outcomes=stop_outcomes,
        )
        calibration["generated_at"] = datetime.now(UTC).isoformat()
        return calibration

    async def _continuous_model_weight_evidence(self, mode: str) -> dict[str, Any]:
        service = getattr(self, "continuous_model_weight_evidence_service", None)
        if service is None:
            service = ContinuousModelWeightEvidenceService()
            self.continuous_model_weight_evidence_service = service
        # Evidence queries are optional paper context. Start/continue the
        # single-flight refresh without making the analysis round wait on DB
        # aggregation; later rounds consume the populated cache.
        return await service.report(mode, wait_for_refresh=False)

    def _continuous_model_weight_report(
        self,
        *,
        mode: str,
        market_regime: dict[str, Any],
        evidence: dict[str, Any],
        contribution: dict[str, Any],
        snapshot_version: int,
    ) -> dict[str, Any]:
        if mode != "paper":
            return {}
        scenario = continuous_model_weight_scenario(mode, market_regime)
        evidence_version = str(evidence.get("generated_at") or "cold_start")
        cache_key = f"{scenario}:{snapshot_version}:{evidence_version}"
        cache = getattr(self, "_continuous_model_weight_snapshot_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._continuous_model_weight_snapshot_cache = cache
        cached = cache.get(cache_key)
        if isinstance(cached, dict):
            return cached
        policy = getattr(self, "continuous_model_weight_policy", None)
        if policy is None:
            policy = ContinuousModelWeightPolicy()
            self.continuous_model_weight_policy = policy
        report = policy.build(
            execution_mode="paper",
            market_regime=market_regime,
            health_report=self._safe_dict(evidence.get("health")),
            specialist_report=self._safe_dict(evidence.get("specialist_shadow")),
            contribution_performance=contribution,
        )
        report["performance_snapshot_version"] = snapshot_version
        report["evidence_snapshot"] = {
            "available": evidence.get("available") is True,
            "generated_at": evidence.get("generated_at"),
            "expires_at": evidence.get("expires_at"),
            "fallback": ("none" if evidence.get("available") is True else "cold_start_weights"),
        }
        if len(cache) >= 16:
            cache.pop(next(iter(cache)))
        cache[cache_key] = report
        return report

    def _market_analysis_selector_policy(self) -> MarketAnalysisSelectionPolicy:
        policy = getattr(self, "market_analysis_selector", None)
        if policy is not None:
            return policy
        policy = MarketAnalysisSelectionPolicy(
            normalize_symbol=self._normalize_position_symbol,
            advantage_scorer=self._feature_opportunity_score,
            params=MARKET_ANALYSIS_SELECTION_PARAMS,
        )
        self.market_analysis_selector = policy
        return policy

    def _market_defer_tracker(self) -> MarketAnalysisDeferTracker:
        tracker = getattr(self, "market_analysis_defer_tracker", None)
        if tracker is not None:
            return tracker
        tracker = MarketAnalysisDeferTracker(
            normalize_symbol=self._normalize_position_symbol,
        )
        self.market_analysis_defer_tracker = tracker
        return tracker

    def _market_scan_pool_symbols(
        self,
        available: list[dict[str, Any]],
        *,
        pool_limit: int,
    ) -> list[str]:
        """Keep deferred candidates in the discovery pool before applying caps.

        OKX sorts the available universe by activity. A deferred low-activity
        symbol can therefore disappear before the rotating feature-fetch
        budget ever gets a chance to prioritize it. Reserve the head of the
        bounded discovery pool for retryable candidates, then fill the
        remaining slots with the normal activity-ranked universe.
        """

        limit = max(int(pool_limit or 0), 1)
        rows = [row for row in available if isinstance(row, dict)]
        by_key = {
            self._normalize_position_symbol(row.get("symbol")): str(row.get("symbol"))
            for row in rows
            if self._normalize_position_symbol(row.get("symbol"))
        }
        deferred_symbols = self._market_defer_tracker().ordered_symbols()
        deferred_available = [
            by_key[key]
            for symbol in deferred_symbols
            if (key := self._normalize_position_symbol(symbol)) in by_key
        ]
        ranked_symbols = [
            str(row.get("symbol")) for row in rows if str(row.get("symbol") or "").strip()
        ]
        return self.entry_symbol_universe.dedupe_symbols([*deferred_available, *ranked_symbols])[
            :limit
        ]

    def _market_defer_snapshot(
        self,
        *,
        monitoring_active: bool | None = None,
    ) -> dict[str, Any]:
        snapshot = self._market_defer_tracker().snapshot(
            coverage_target_seconds=MARKET_ANALYSIS_SELECTION_PARAMS.coverage_target_seconds,
        )
        if monitoring_active is None:
            monitoring_active = bool(
                getattr(self, "_running", False)
                and not self._safe_dict(getattr(self, "_new_pair_pause_reasons", {})).get(
                    ENSEMBLE_TRADER_NAME
                )
            )
        selection = self._safe_dict(
            getattr(self, "_last_market_analysis_selection_diagnostics", {})
        )
        coverage_due_symbols = list(selection.get("coverage_due_symbols") or [])
        coverage_overdue_symbols = list(selection.get("coverage_overdue_symbols") or [])
        coverage_due_never_analyzed_symbols = list(
            selection.get("coverage_due_never_analyzed_symbols") or []
        )
        # Private execution capability is not a market-analysis requirement.
        # A symbol can be intentionally excluded from the observation queue
        # after OKX marks its paper/live instrument unavailable.  Do not leave
        # that stale selection snapshot as an overdue coverage blocker.
        try:
            model_mode = self._get_model_execution_mode(ENSEMBLE_TRADER_NAME)
        except (AttributeError, KeyError, TypeError, ValueError):
            model_mode = "paper"
        execution_unavailable_keys = {
            self._normalize_position_symbol(symbol)
            for symbol in self._entry_unavailable_cache_for_mode(model_mode)
            if self._normalize_position_symbol(symbol)
        }

        def coverage_symbols_excluding_execution_unavailable(values: Any) -> list[str]:
            return [
                str(symbol)
                for symbol in values or []
                if self._normalize_position_symbol(symbol) not in execution_unavailable_keys
            ]

        execution_unavailable_due_symbols = [
            str(symbol)
            for symbol in coverage_due_symbols
            if self._normalize_position_symbol(symbol) in execution_unavailable_keys
        ]
        coverage_due_symbols = coverage_symbols_excluding_execution_unavailable(
            coverage_due_symbols
        )
        coverage_overdue_symbols = coverage_symbols_excluding_execution_unavailable(
            coverage_overdue_symbols
        )
        coverage_due_never_analyzed_symbols = coverage_symbols_excluding_execution_unavailable(
            coverage_due_never_analyzed_symbols
        )
        selection_evidence_available = bool(selection.get("generated_at"))
        snapshot["monitoring_active"] = bool(monitoring_active)
        snapshot["candidate_coverage_evidence_available"] = selection_evidence_available
        snapshot["candidate_selection_generated_at"] = selection.get("generated_at")
        snapshot["candidate_count"] = int(selection.get("candidate_count") or 0)
        snapshot["candidate_coverage_target_seconds"] = selection.get("coverage_target_seconds")
        snapshot["coverage_due_count"] = len(coverage_due_symbols)
        snapshot["coverage_due_symbols"] = coverage_due_symbols[:50]
        snapshot["coverage_overdue_count"] = len(coverage_overdue_symbols)
        snapshot["coverage_overdue_symbols"] = coverage_overdue_symbols[:50]
        snapshot["coverage_due_never_analyzed_count"] = len(coverage_due_never_analyzed_symbols)
        snapshot["coverage_due_never_analyzed_symbols"] = coverage_due_never_analyzed_symbols[:50]
        snapshot["coverage_due_execution_unavailable_count"] = len(
            execution_unavailable_due_symbols
        )
        snapshot["coverage_due_execution_unavailable_symbols"] = execution_unavailable_due_symbols[
            :50
        ]
        snapshot["coverage_due_resolved_count"] = int(
            selection.get("coverage_due_resolved_count") or 0
        )
        snapshot["coverage_due_resolved_symbols"] = list(
            selection.get("coverage_due_resolved_symbols") or []
        )[:50]
        snapshot["coverage_window_evaluable"] = bool(
            monitoring_active and selection_evidence_available
        )
        snapshot["coverage_window_met"] = (
            bool(snapshot.get("pending_coverage_window_met") and not coverage_overdue_symbols)
            if snapshot["coverage_window_evaluable"]
            else None
        )
        return snapshot

    def _market_hydration_unavailable_symbols(
        self,
        diagnostics: dict[str, Any] | None,
    ) -> list[str]:
        pending_keys = {
            self._normalize_position_symbol(symbol)
            for symbol in self._market_hydration_pending_symbols(diagnostics)
            if self._normalize_position_symbol(symbol)
        }
        symbols: list[str] = []
        seen: set[str] = set()
        for item in self._safe_dict(diagnostics).get("unavailable_symbols") or []:
            symbol = item.get("symbol") if isinstance(item, dict) else item
            key = self._normalize_position_symbol(symbol)
            if not key or key in seen or key in pending_keys:
                continue
            seen.add(key)
            symbols.append(str(symbol))
        return symbols

    def _market_hydration_pending_symbols(
        self,
        diagnostics: dict[str, Any] | None,
    ) -> list[str]:
        """Return symbols waiting for background indicator preparation.

        A background prewarm wait is not an analysis failure.  Keeping it out
        of the normal defer tracker prevents a healthy cache warm-up from
        becoming an overdue/blocked analysis candidate while the worker keeps
        retrying it independently.
        """

        pending: list[str] = []
        seen: set[str] = set()
        safe_diagnostics = self._safe_dict(diagnostics)
        declared = safe_diagnostics.get("pending_symbols") or []
        rows = safe_diagnostics.get("unavailable_symbols") or []
        for item in [*declared, *rows]:
            if isinstance(item, dict):
                source = str(item.get("source") or "")
                reason = str(item.get("reason") or "")
                if (
                    source != "background_prewarm_pending"
                    and reason != "background_indicator_prewarm_pending"
                ):
                    continue
                symbol = item.get("symbol")
            else:
                symbol = item
            key = self._normalize_position_symbol(symbol)
            if key and key not in seen:
                seen.add(key)
                pending.append(str(symbol))
        return pending

    def _complete_resolved_market_candidates(
        self,
        considered_symbols: list[str] | dict[str, Any],
        eligible_symbols: list[str] | dict[str, Any],
        unresolved_keys: set[str],
    ) -> None:
        eligible_keys = {
            self._normalize_position_symbol(symbol)
            for symbol in eligible_symbols
            if self._normalize_position_symbol(symbol)
        }
        for symbol in considered_symbols:
            key = self._normalize_position_symbol(symbol)
            if key and key not in eligible_keys and key not in unresolved_keys:
                self._market_defer_tracker().complete(symbol)

    @staticmethod
    def _persisted_market_analysis_completed(
        reasoning: Any,
        raw_response: Any,
    ) -> bool:
        raw = raw_response if isinstance(raw_response, dict) else {}
        timeout = raw.get("market_model_timeout")
        if isinstance(timeout, dict) and timeout.get("isolated_to_symbol") is True:
            return False
        return "模型分析超过独立时间上限" not in str(reasoning or "")

    async def _ensure_market_analysis_selection_history(
        self,
        *,
        wait_until_ready: bool = False,
    ) -> None:
        """Hydrate cooldown history before selecting any market symbol.

        Selection must not race the database read after a service restart.  A
        bounded wait keeps a slow database from holding the scheduler forever;
        while the read is still pending, callers receive an explicitly empty
        shortlist instead of risking a duplicate analysis.
        """

        policy = self._market_analysis_selector_policy()
        wait_timeout_seconds = (
            None if wait_until_ready else MARKET_ANALYSIS_SELECTION_HISTORY_TIMEOUT_SECONDS
        )
        current_mode = "paper" if mode_manager.is_paper else "live"
        loaded_mode = getattr(self, "_market_analysis_selection_history_mode", None)
        if policy.history_loaded and loaded_mode == current_mode:
            return
        if policy.history_loaded and loaded_mode != current_mode:
            policy.clear()
            self._market_analysis_selection_history_mode = None
        existing = getattr(self, "_market_analysis_selection_history_task", None)
        if isinstance(existing, asyncio.Task) and not existing.done():
            if wait_timeout_seconds is None:
                await asyncio.shield(existing)
            else:
                try:
                    await asyncio.wait_for(
                        asyncio.shield(existing),
                        timeout=wait_timeout_seconds,
                    )
                except TimeoutError:
                    logger.warning(
                        "market analysis cooldown history is still loading; selection deferred",
                        timeout_seconds=wait_timeout_seconds,
                    )
            return
        cutoff = datetime.now(UTC) - timedelta(
            seconds=max(
                int(MARKET_ANALYSIS_SELECTION_PARAMS.coverage_history_seconds),
                int(MARKET_ANALYSIS_SELECTION_PARAMS.cooldown_seconds),
                1,
            )
        )
        feature_columns = [
            cast(AIDecision.feature_snapshot[key].as_float(), Float).label(key)
            for key in MARKET_ANALYSIS_SELECTION_HISTORY_FEATURE_KEYS
        ]

        async def load_rows() -> list[Any]:
            async with get_read_session_ctx() as session:
                return (
                    await session.execute(
                        select(
                            AIDecision.symbol,
                            AIDecision.created_at,
                            AIDecision.reasoning,
                            *feature_columns,
                        )
                        .where(
                            AIDecision.model_name == ENSEMBLE_TRADER_NAME,
                            AIDecision.analysis_type == "market",
                            AIDecision.is_paper == (current_mode == "paper"),
                            AIDecision.created_at >= cutoff,
                        )
                        .order_by(AIDecision.created_at.desc(), AIDecision.id.desc())
                        .limit(
                            min(
                                max(int(MARKET_ANALYSIS_SELECTION_PARAMS.history_limit), 1),
                                MARKET_ANALYSIS_SELECTION_HISTORY_MAX_ROWS,
                            )
                        )
                    )
                ).all()

        async def hydrate() -> None:
            try:
                rows = await load_rows()
                remembered_symbols: set[str] = set()
                for row in rows:
                    row_values = row._mapping if hasattr(row, "_mapping") else vars(row)
                    if not self._persisted_market_analysis_completed(
                        row_values.get("reasoning"),
                        {},
                    ):
                        continue
                    symbol = str(row.symbol or "")
                    symbol_key = self._normalize_position_symbol(symbol)
                    if not symbol_key or symbol_key in remembered_symbols:
                        continue
                    remembered_symbols.add(symbol_key)
                    feature_snapshot = {
                        key: row_values.get(key)
                        for key in MARKET_ANALYSIS_SELECTION_HISTORY_FEATURE_KEYS
                        if row_values.get(key) is not None
                    }
                    policy.remember(
                        symbol,
                        feature_snapshot,
                        observed_at=row.created_at,
                    )
                policy.history_loaded = True
                self._market_analysis_selection_history_mode = current_mode
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "recent market analysis selection history load failed",
                    error=safe_error_text(exc),
                )
            finally:
                if (
                    getattr(self, "_market_analysis_selection_history_task", None)
                    is asyncio.current_task()
                ):
                    self._market_analysis_selection_history_task = None

        task = asyncio.create_task(hydrate())
        self._market_analysis_selection_history_task = task
        task.add_done_callback(_consume_task_result)
        try:
            if wait_timeout_seconds is None:
                await asyncio.shield(task)
            else:
                await asyncio.wait_for(
                    asyncio.shield(task),
                    timeout=wait_timeout_seconds,
                )
        except TimeoutError:
            logger.warning(
                "market analysis cooldown history load timed out; selection deferred",
                timeout_seconds=wait_timeout_seconds,
            )

    def _select_market_analysis_candidates(
        self,
        feature_vectors: dict[str, Any],
        limit: int,
        *,
        analysis_budget_context: dict[str, Any],
    ) -> dict[str, Any]:
        policy = self._market_analysis_selector_policy()
        if not policy.history_loaded:
            diagnostics = {
                "version": policy.VERSION,
                "read_only": True,
                "is_entry_gate": False,
                "candidate_count": len(feature_vectors or {}),
                "final_limit": max(0, int(limit or 0)),
                "selected_count": 0,
                "selected_symbols": [],
                "cooldown_history_ready": False,
                "underfill_reason": "cooldown_history_not_ready",
                "generated_at": datetime.now(UTC).isoformat(),
                "reason": (
                    "Recent-analysis history is not ready after a bounded load window; "
                    "defer this shortlist rather than risk duplicate expert calls."
                ),
                "diagnostic_boundary": (
                    "Analysis scheduling only; no entry permission or risk threshold is changed."
                ),
            }
            self._last_market_analysis_selection_diagnostics = diagnostics
            analysis_budget_context["market_analysis_selection"] = diagnostics
            analysis_budget_context["recent_market_analysis_dedupe"] = {
                "read_only": True,
                "is_entry_gate": False,
                "skipped_count": len(feature_vectors or {}),
                "skipped_symbols": list(feature_vectors or {})[:50],
                "cooldown_history_ready": False,
                "reason": "cooldown_history_not_ready",
            }
            return {}
        model_mode = self._get_model_execution_mode(ENSEMBLE_TRADER_NAME)
        unavailable_symbols = set(self._entry_unavailable_cache_for_mode(model_mode))
        excluded_symbols = [
            symbol
            for symbol in feature_vectors
            if self._normalize_position_symbol(symbol) in unavailable_symbols
        ]
        candidates = {
            symbol: feature
            for symbol, feature in feature_vectors.items()
            if self._normalize_position_symbol(symbol) not in unavailable_symbols
        }
        verified_by_mode = self._safe_dict(getattr(self, "_verified_entry_symbols_by_mode", {}))
        verified_symbols = set(verified_by_mode.get(model_mode, set()) or set())
        verified_symbols.difference_update(unavailable_symbols)
        guard = getattr(self, "same_symbol_reentry_guard", None)
        cooling = guard.paper_cooling_symbols() if model_mode == "paper" and guard else set()
        result = policy.select(
            candidates,
            limit,
            execution_verified_symbols=verified_symbols,
            reentry_cooling_symbols=cooling,
        )
        diagnostics = self._safe_dict(result.diagnostics)
        diagnostics["execution_unavailable_excluded_symbols"] = excluded_symbols
        diagnostics["execution_unavailable_excluded_count"] = len(excluded_symbols)
        self._last_market_analysis_selection_diagnostics = diagnostics
        analysis_budget_context["market_analysis_selection"] = diagnostics
        analysis_budget_context["recent_market_analysis_dedupe"] = {
            "read_only": True,
            "is_entry_gate": False,
            "skipped_count": int(diagnostics.get("skipped_count") or 0),
            "skipped_symbols": list(diagnostics.get("skipped_symbols") or []),
            "cooldown_excluded_count": int(diagnostics.get("cooldown_excluded_count") or 0),
            "cooldown_excluded_symbols": list(diagnostics.get("cooldown_excluded_symbols") or []),
            "cooldown_underfilled": bool(diagnostics.get("cooldown_underfilled")),
            "reason": (
                "completed market symbols stay out for the full cooldown, including material "
                "short-cycle feature changes"
            ),
        }
        logger.info(
            "market analysis value shortlist",
            candidate_count=diagnostics.get("candidate_count"),
            selected_count=diagnostics.get("selected_count"),
            selected_symbols=diagnostics.get("selected_symbols"),
            execution_verified_selected_symbols=[
                symbol
                for symbol in result.selected
                if self._normalize_position_symbol(symbol) in verified_symbols
            ],
            recent_candidate_count=diagnostics.get("recent_candidate_count"),
            recent_unchanged_candidate_count=diagnostics.get("recent_unchanged_candidate_count"),
            coverage_due_candidate_count=diagnostics.get("coverage_due_candidate_count"),
            coverage_due_symbols=diagnostics.get("coverage_due_symbols"),
            coverage_due_unselected_count=diagnostics.get("coverage_due_unselected_count"),
            coverage_due_unselected_symbols=diagnostics.get("coverage_due_unselected_symbols"),
            coverage_selected_symbols=diagnostics.get("coverage_selected_symbols"),
            oldest_completed_analysis_age_seconds=diagnostics.get(
                "oldest_completed_analysis_age_seconds"
            ),
            skipped_symbols=diagnostics.get("skipped_symbols"),
            cooldown_excluded_symbols=diagnostics.get("cooldown_excluded_symbols"),
            cooldown_underfilled=diagnostics.get("cooldown_underfilled"),
            recent_material_change_count=diagnostics.get("recent_material_change_count"),
        )
        return self._order_market_analysis_candidates_for_coverage(
            result.selected,
            diagnostics.get("coverage_selected_symbols") or [],
            diagnostics.get("coverage_overdue_symbols") or [],
        )

    @staticmethod
    def _order_market_analysis_candidates_for_coverage(
        selected: dict[str, Any],
        coverage_symbols: list[str],
        overdue_symbols: list[str],
    ) -> dict[str, Any]:
        """Start truly overdue coverage AI work before advantage candidates."""

        if not selected or not coverage_symbols or not overdue_symbols:
            return dict(selected)
        selected_keys = set(selected)
        overdue_keys = set(overdue_symbols)
        coverage_first = [
            symbol
            for symbol in coverage_symbols
            if symbol in selected_keys and symbol in overdue_keys
        ]
        coverage_keys = set(coverage_first)
        return {
            symbol: selected[symbol]
            for symbol in [
                *coverage_first,
                *(symbol for symbol in selected if symbol not in coverage_keys),
            ]
        }

    def _remember_market_analysis_observation(self, symbol: str, feature: Any) -> None:
        self._market_analysis_selector_policy().remember(symbol, feature)
        self._mark_market_analysis_coverage_completed(symbol)

    def _mark_market_analysis_coverage_completed(self, symbol: str) -> None:
        diagnostics = self._safe_dict(
            getattr(self, "_last_market_analysis_selection_diagnostics", {})
        )
        key = self._normalize_position_symbol(symbol)
        if not diagnostics or not key:
            return

        def without_symbol(values: Any) -> list[str]:
            return [
                str(value)
                for value in values or []
                if self._normalize_position_symbol(value) != key
            ]

        due_before = list(diagnostics.get("coverage_due_symbols") or [])
        was_due = any(self._normalize_position_symbol(value) == key for value in due_before)
        diagnostics["coverage_due_symbols"] = without_symbol(due_before)
        diagnostics["coverage_due_candidate_count"] = len(diagnostics["coverage_due_symbols"])
        overdue_before = list(diagnostics.get("coverage_overdue_symbols") or [])
        was_overdue = any(self._normalize_position_symbol(value) == key for value in overdue_before)
        diagnostics["coverage_overdue_symbols"] = without_symbol(overdue_before)
        diagnostics["coverage_overdue_candidate_count"] = len(
            diagnostics["coverage_overdue_symbols"]
        )
        never_analyzed_before = list(diagnostics.get("coverage_due_never_analyzed_symbols") or [])
        diagnostics["coverage_due_never_analyzed_symbols"] = without_symbol(never_analyzed_before)
        diagnostics["coverage_due_never_analyzed_count"] = len(
            diagnostics["coverage_due_never_analyzed_symbols"]
        )
        diagnostics["coverage_due_unselected_symbols"] = without_symbol(
            diagnostics.get("coverage_due_unselected_symbols")
        )
        diagnostics["coverage_due_unselected_count"] = len(
            diagnostics["coverage_due_unselected_symbols"]
        )

        was_never_analyzed = False
        for collection_name in ("selected", "candidate_sample"):
            for item in diagnostics.get(collection_name) or []:
                if not isinstance(item, dict) or (
                    self._normalize_position_symbol(item.get("symbol")) != key
                ):
                    continue
                was_never_analyzed = was_never_analyzed or item.get("never_analyzed") is True
                item["recent_age_seconds"] = 0.0
                item["recent"] = True
                item["recent_unchanged"] = False
                item["never_analyzed"] = False
                item["coverage_due"] = False
                item["selection_status"] = "completed_this_round"
        if was_never_analyzed:
            diagnostics["never_analyzed_candidate_count"] = max(
                int(diagnostics.get("never_analyzed_candidate_count") or 0) - 1,
                0,
            )
        if was_due or was_overdue:
            resolved = list(diagnostics.get("coverage_due_resolved_symbols") or [])
            if not any(self._normalize_position_symbol(value) == key for value in resolved):
                resolved.append(str(symbol))
            diagnostics["coverage_due_resolved_symbols"] = resolved
            diagnostics["coverage_due_resolved_count"] = len(resolved)

    def _rank_auto_feature_vectors(
        self,
        feature_vectors: dict[str, Any],
        limit: int,
    ) -> dict[str, Any]:
        execution_availability = self._safe_dict(
            self._safe_dict(getattr(self, "_last_auto_feature_rank_diagnostics", None)).get(
                "execution_availability"
            )
        )
        result = self.entry_feature_ranker.rank(
            feature_vectors,
            limit,
            # Market analysis coverage is separate from entry permission. The
            # ranker may fill unused observation slots with valid analysis-only
            # symbols; execution gates still decide whether an order is allowed.
            allow_analysis_fallback=True,
            # Keep one complete relative-quality candidate eligible for the
            # normal AI, market-data, risk, and exchange execution gates when
            # strict cross-sectional medians have no intersection.
            allow_relative_quality_fallback=True,
        )
        # A valid snapshot can still fail the dynamic cross-sectional entry
        # tier. Keep it in the observation pool when the ranker is underfilled;
        # the execution boundary below marks these symbols observation-only.
        if len(result.selected) < max(0, int(limit or 0)):
            selected_keys = {self._normalize_position_symbol(symbol) for symbol in result.selected}
            fallback_items = [
                (symbol, feature)
                for symbol, feature in feature_vectors.items()
                if self._normalize_position_symbol(symbol) not in selected_keys
                and self._is_valid_feature_vector(feature)
            ]
            fallback_items.sort(
                key=lambda item: self._feature_opportunity_score(item[1]),
                reverse=True,
            )
            remaining = max(int(limit or 0) - len(result.selected), 0)
            for symbol, feature in fallback_items[:remaining]:
                result.selected[symbol] = feature
            if fallback_items:
                diagnostics = result.diagnostics
                existing = list(diagnostics.get("analysis_only_selected_symbols") or [])
                existing.extend(symbol for symbol, _feature in fallback_items[:remaining])
                diagnostics["analysis_only_selected_symbols"] = list(dict.fromkeys(existing))
                diagnostics["analysis_only_selected_count"] = len(
                    diagnostics["analysis_only_selected_symbols"]
                )
                diagnostics["selected"] = len(result.selected)
                diagnostics["rank_underfilled"] = len(result.selected) < max(0, int(limit or 0))
                diagnostics["rank_underfill_reason"] = (
                    "insufficient_tradeable_or_secondary_candidates"
                    if diagnostics["rank_underfilled"]
                    else ""
                )
        # Indicator hydration re-ranks the same round after its capability
        # probe. Preserve that probe's audit snapshot; each new round clears
        # _last_auto_feature_rank_diagnostics before its first ranking pass.
        if execution_availability:
            result.diagnostics["execution_availability"] = dict(execution_availability)
            # Indicator hydration re-ranks the shortlist.  The ranker is
            # intentionally allowed to fill observation slots, but it must
            # not undo the capability boundary established immediately
            # before hydration.  Without this second boundary, a verified
            # candidate round could expand back into the whole
            # ``analysis_only`` tail and monopolize the single-worker model.
            unavailable_keys = {
                self._normalize_position_symbol(item.get("symbol"))
                for item in execution_availability.get("unavailable", [])
                if isinstance(item, dict) and self._normalize_position_symbol(item.get("symbol"))
            }
            unverified_keys = {
                self._normalize_position_symbol(item.get("symbol"))
                for item in execution_availability.get("analysis_only_execution_unverified", [])
                if isinstance(item, dict) and self._normalize_position_symbol(item.get("symbol"))
            }
            verified_keys = {
                self._normalize_position_symbol(symbol)
                for symbol in feature_vectors
                if self._normalize_position_symbol(symbol) not in unavailable_keys | unverified_keys
            }
            if verified_keys:
                ranked_verified = [
                    symbol
                    for symbol in result.selected
                    if self._normalize_position_symbol(symbol) in verified_keys
                ]
                ranked_unverified = [
                    symbol
                    for symbol in result.selected
                    if self._normalize_position_symbol(symbol) in unverified_keys
                ]
                constrained_unverified = ranked_unverified[:MARKET_ANALYSIS_ONLY_FALLBACK_LIMIT]
                constrained_symbols = list(dict.fromkeys(ranked_verified + constrained_unverified))
                constrained_selected = {
                    symbol: feature_vectors[symbol]
                    for symbol in constrained_symbols
                    if symbol in feature_vectors
                }
                result.selected.clear()
                result.selected.update(constrained_selected)
                result.diagnostics["analysis_only_selected_symbols"] = [
                    symbol for symbol in constrained_symbols if symbol in ranked_unverified
                ]
                result.diagnostics["analysis_only_selected_count"] = len(
                    result.diagnostics["analysis_only_selected_symbols"]
                )
                result.diagnostics["analysis_only_fallback_limit"] = (
                    MARKET_ANALYSIS_ONLY_FALLBACK_LIMIT if ranked_unverified else 0
                )
                result.diagnostics["analysis_only_fallback_truncated_count"] = max(
                    len(unverified_keys) - len(constrained_unverified),
                    0,
                )
                result.diagnostics["execution_verified_selected_count"] = len(ranked_verified)
                result.diagnostics["selected"] = len(result.selected)
        logger.info(
            "auto opportunity shortlist",
            **result.diagnostics,
        )
        self._last_auto_feature_rank_diagnostics = result.diagnostics
        selected_symbols = {
            self._normalize_position_symbol(symbol)
            for symbol in result.selected
            if self._normalize_position_symbol(symbol)
        }
        analysis_only_symbols = {
            self._normalize_position_symbol(symbol)
            for symbol in result.diagnostics.get("analysis_only_selected_symbols", [])
            if self._normalize_position_symbol(symbol)
        }
        self._market_analysis_only_symbols.difference_update(
            selected_symbols - analysis_only_symbols
        )
        self._market_analysis_only_symbols.update(analysis_only_symbols)
        return result.selected

    def _entry_unavailable_cache_path(self) -> Path:
        return settings.data_dir / "entry_instrument_unavailable_cache.json"

    def _load_unavailable_entry_symbol_cache(self) -> None:
        """Restore durable negative capability results after a service restart."""

        path = self._entry_unavailable_cache_path()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, TypeError, ValueError):
            return
        if not isinstance(payload, Mapping):
            return
        now = datetime.now(UTC)
        restored: dict[str, dict[str, dict[str, Any]]] = {"paper": {}, "live": {}}
        for mode in restored:
            rows = payload.get(mode)
            if not isinstance(rows, Mapping):
                continue
            for symbol, facts in rows.items():
                if not isinstance(facts, Mapping):
                    continue
                # Migrate the persisted cache to the single current policy.
                # Older releases stored transient compatibility failures with
                # multi-hour expirations; retaining those rows would keep
                # recovered instruments out of the candidate pool after a
                # restart.
                cache_ttl = entry_instrument_unavailable_cache_ttl(facts)
                if cache_ttl is None:
                    continue
                expires_at = str(facts.get("expires_at") or "")
                try:
                    expires = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
                    expires = expires if expires.tzinfo else expires.replace(tzinfo=UTC)
                except (TypeError, ValueError):
                    continue
                observed_at = None
                for timestamp_key in ("generated_at", "cached_at"):
                    try:
                        observed = datetime.fromisoformat(
                            str(facts.get(timestamp_key) or "").replace("Z", "+00:00")
                        )
                        observed_at = min(
                            observed if observed.tzinfo else observed.replace(tzinfo=UTC),
                            now,
                        )
                    except (TypeError, ValueError):
                        continue
                    break
                if observed_at is None:
                    continue
                expires = min(expires, observed_at + timedelta(seconds=cache_ttl))
                if expires <= now:
                    continue
                normalized_symbol = self._normalize_position_symbol(str(symbol))
                if not normalized_symbol:
                    continue
                restored_facts = dict(facts)
                restored_facts["expires_at"] = expires.isoformat()
                restored[mode][normalized_symbol] = restored_facts
        self._unavailable_entry_symbols_by_mode = restored

    def _persist_unavailable_entry_symbol_cache(self) -> None:
        if getattr(self, "_entry_unavailable_cache_persist_enabled", False) is not True:
            return
        payload = getattr(self, "_unavailable_entry_symbols_by_mode", {})
        if not isinstance(payload, Mapping):
            return
        path = self._entry_unavailable_cache_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            temporary.replace(path)
        except OSError as exc:
            logger.warning(
                "persisting unavailable entry instrument cache failed",
                error=safe_error_text(exc, limit=180),
            )

    def _entry_unavailable_cache_for_mode(self, mode: str) -> dict[str, dict[str, Any]]:
        caches = getattr(self, "_unavailable_entry_symbols_by_mode", None)
        if not isinstance(caches, dict):
            caches = {"paper": {}, "live": {}}
            self._unavailable_entry_symbols_by_mode = caches
        key = "live" if str(mode).lower() == "live" else "paper"
        rows = caches.setdefault(key, {})
        if not isinstance(rows, dict):
            rows = {}
            caches[key] = rows
        now = datetime.now(UTC)
        expired = []
        for symbol, facts in rows.items():
            if not isinstance(facts, Mapping):
                expired.append(symbol)
                continue
            try:
                expires = datetime.fromisoformat(
                    str(facts.get("expires_at") or "").replace("Z", "+00:00")
                )
                expires = expires if expires.tzinfo else expires.replace(tzinfo=UTC)
            except (TypeError, ValueError):
                expired.append(symbol)
                continue
            if expires <= now:
                expired.append(symbol)
        for symbol in expired:
            rows.pop(symbol, None)
        return rows

    def _remember_unavailable_entry_symbol(
        self,
        mode: str,
        symbol: str,
        facts: Mapping[str, Any],
        *,
        persist: bool = True,
        ttl_seconds: float | None = None,
    ) -> None:
        normalized_symbol = self._normalize_position_symbol(symbol)
        if not normalized_symbol:
            return
        rows = self._entry_unavailable_cache_for_mode(mode)
        if is_okx_pair_compliance_restriction(rows.get(normalized_symbol)) and (
            not is_okx_pair_compliance_restriction(dict(facts))
        ):
            return
        ttl = (
            float(ttl_seconds)
            if ttl_seconds is not None
            else entry_instrument_unavailable_cache_ttl(facts)
        )
        if ttl is None or ttl <= 0:
            return
        now = datetime.now(UTC)
        observed_at = now
        try:
            generated_at = datetime.fromisoformat(
                str(facts.get("generated_at") or "").replace("Z", "+00:00")
            )
            generated_at = generated_at if generated_at.tzinfo else generated_at.replace(tzinfo=UTC)
            observed_at = min(generated_at, now)
        except (TypeError, ValueError):
            pass
        expires_at = observed_at + timedelta(seconds=ttl)
        if expires_at <= now:
            return
        payload = dict(facts)
        payload.update(
            {
                "available": False,
                "symbol": normalized_symbol,
                "cache_hit": True,
                "analysis_only": True,
                "execution_verified": False,
                "source": "trading_service_negative_entry_capability_cache",
                "cached_at": observed_at.isoformat(),
                "expires_at": expires_at.isoformat(),
            }
        )
        rows[normalized_symbol] = payload
        verified_by_mode = self._safe_dict(getattr(self, "_verified_entry_symbols_by_mode", {}))
        selected_mode = "live" if str(mode).lower() == "live" else "paper"
        verified = verified_by_mode.get(selected_mode)
        if isinstance(verified, set):
            verified.discard(normalized_symbol)
        if persist:
            self._persist_unavailable_entry_symbol_cache()

    async def _filter_entry_instrument_shortlist(
        self,
        feature_vectors: dict[str, Any],
        limit: int,
        model_mode: str,
    ) -> dict[str, Any]:
        """Build the observation shortlist and annotate execution eligibility.

        Private OKX availability is an execution permission, not a market
        observation permission. Unverified instruments remain eligible for
        read-only analysis and are blocked later by the composed entry gate.
        """

        target = max(0, int(limit or 0))
        if target <= 0 or not feature_vectors:
            return {}
        if not isinstance(getattr(self, "_market_analysis_only_symbols", None), set):
            self._market_analysis_only_symbols = set()
        selected_mode = "live" if str(model_mode).lower() == "live" else "paper"
        verified_by_mode = getattr(self, "_verified_entry_symbols_by_mode", {})
        verified_by_mode = verified_by_mode if isinstance(verified_by_mode, dict) else {}
        verified_symbols = set(verified_by_mode.get(selected_mode, set()) or set())
        unavailable_by_mode = dict(self._entry_unavailable_cache_for_mode(selected_mode))
        unavailable_symbols = set(unavailable_by_mode)
        verified_symbols.difference_update(unavailable_symbols)
        # Refresh independently; use a bounded wait only when no verified
        # candidate is available, then consume one current cache snapshot.
        executor = (
            getattr(self, "_okx_live", None)
            if selected_mode == "live"
            else getattr(self, "_okx_paper", None)
        )
        if executor is not None and getattr(executor, "_connected", True) is False:
            executor = None
        if executor is None:
            executor_task = asyncio.create_task(self._get_okx_executor_for_mode(selected_mode))
            try:
                executor = await asyncio.wait_for(asyncio.shield(executor_task), timeout=0.5)
            except Exception as exc:
                if not executor_task.done():

                    def _deferred_executor_ready(task: asyncio.Task) -> None:
                        try:
                            ready_executor = task.result()
                        except (asyncio.CancelledError, Exception) as callback_exc:
                            logger.warning(
                                "deferred market instrument executor initialization failed",
                                mode=selected_mode,
                                error=safe_error_text(callback_exc, limit=180),
                            )
                            return
                        self._schedule_market_instrument_availability_refresh(
                            ready_executor,
                            list(feature_vectors),
                            target_count=target,
                            mode=selected_mode,
                        )

                    executor_task.add_done_callback(_deferred_executor_ready)
                else:
                    _consume_task_result(executor_task)
                logger.warning(
                    "market instrument executor unavailable during analysis; using verified cache",
                    mode=selected_mode,
                    error=safe_error_text(exc, limit=180),
                )

        if executor is not None:
            self._schedule_market_instrument_availability_refresh(
                executor,
                list(feature_vectors),
                target_count=target,
                mode=selected_mode,
            )
            # The refresh is deliberately out of the market-analysis critical
            # path, but it must start before this round returns; otherwise the
            # next round observes an empty capability cache and repeats the
            # same unverified shortlist.
            await asyncio.sleep(0)

        # If this round has no verified executable candidate at all, consume
        # the refresh already started above for a very short bounded wait.
        # This prevents an unsupported instrument from reaching model analysis
        # first and failing only at the final entry gate, while preserving the
        # non-blocking path whenever a verified candidate is already available.
        feature_keys = {self._normalize_position_symbol(symbol) for symbol in feature_vectors}
        if not verified_symbols.intersection(feature_keys):
            refresh_tasks = getattr(self, "_market_instrument_refresh_tasks", {})
            refresh_task = (
                refresh_tasks.get(selected_mode) if isinstance(refresh_tasks, dict) else None
            )
            if isinstance(refresh_task, asyncio.Task) and not refresh_task.done():
                try:
                    await asyncio.wait_for(
                        asyncio.shield(refresh_task),
                        timeout=MARKET_INSTRUMENT_SHORTLIST_WAIT_SECONDS,
                    )
                except TimeoutError:
                    pass

        # A fast refresh can already be done after the scheduling yield. Its
        # result must be consumed just like a refresh completed during a wait.
        unavailable_by_mode = dict(self._entry_unavailable_cache_for_mode(selected_mode))
        unavailable_symbols = set(unavailable_by_mode)
        refreshed_verified_by_mode = getattr(self, "_verified_entry_symbols_by_mode", {})
        if isinstance(refreshed_verified_by_mode, dict):
            verified_by_mode = refreshed_verified_by_mode
        verified_symbols = set(verified_by_mode.get(selected_mode, set()) or set())
        verified_symbols.difference_update(unavailable_symbols)

        selected = [
            symbol
            for symbol in feature_vectors
            if self._normalize_position_symbol(symbol) in verified_symbols
        ]
        selected.extend(
            symbol
            for symbol in feature_vectors
            if symbol not in selected
            and self._normalize_position_symbol(symbol) not in unavailable_symbols
        )
        selected = selected[:target]
        availability = {
            symbol: {
                **(
                    dict(unavailable_by_mode[self._normalize_position_symbol(symbol)])
                    if self._normalize_position_symbol(symbol) in unavailable_by_mode
                    else {
                        "available": (
                            True
                            if self._normalize_position_symbol(symbol) in verified_symbols
                            else None
                        ),
                        "reason": (
                            "cached_okx_private_account_instrument_verified"
                            if self._normalize_position_symbol(symbol) in verified_symbols
                            else "okx_private_entry_instrument_probe_deferred"
                        ),
                        "cache_hit": self._normalize_position_symbol(symbol) in verified_symbols,
                        "analysis_only": self._normalize_position_symbol(symbol)
                        not in verified_symbols,
                        "execution_verified": self._normalize_position_symbol(symbol)
                        in verified_symbols,
                    }
                ),
            }
            for symbol in feature_vectors
        }
        shortlist = {
            "selected_symbols": selected,
            "availability": availability,
            "evaluated_count": len(verified_symbols.intersection(feature_vectors)),
            "probed_count": 0,
            "cache_hit_count": len(verified_symbols.intersection(feature_vectors)),
            "skipped_after_target_count": max(len(feature_vectors) - len(selected), 0),
            "timeout": False,
            "background_refresh_scheduled": executor is not None,
        }
        logger.info(
            "market instrument availability deferred to background refresh",
            mode=selected_mode,
            selected_count=len(selected),
            cached_verified_count=len(verified_symbols.intersection(feature_vectors)),
            refresh_scheduled=executor is not None,
        )
        availability = self._safe_dict(shortlist.get("availability"))
        execution_blocked_reasons = {
            "okx_private_entry_instrument_unavailable",
            "okx_entry_live_execution_environment_incompatible",
        }

        def candidate_state(symbol: str) -> str:
            facts = self._safe_dict(availability.get(symbol))
            if facts.get("available") is True:
                return "execution_verified"
            if (
                str(facts.get("error_code") or "") == "51001"
                or str(facts.get("reason") or "") in execution_blocked_reasons
            ):
                return "execution_unavailable"
            return "analysis_only_execution_unverified"

        # Known execution-incompatible instruments no longer consume an
        # analysis slot. Continue down the ranked universe so paper training
        # observes candidates that can actually become orders. Temporarily
        # unverified instruments stay eligible for analysis and still fail
        # closed at the composed entry gate.
        availability_selected = [
            str(symbol)
            for symbol in shortlist.get("selected_symbols") or []
            if str(symbol) in feature_vectors
            and candidate_state(str(symbol)) != "execution_unavailable"
        ]
        selected_order = [
            symbol
            for symbol in dict.fromkeys(availability_selected)
            if candidate_state(symbol) == "execution_verified"
        ]
        unverified_order = [
            str(symbol)
            for symbol in feature_vectors
            if str(symbol) not in selected_order
            and candidate_state(str(symbol)) == "analysis_only_execution_unverified"
        ]
        # Preserve a bounded read-only exploration tail while prioritizing
        # every currently executable symbol.  An unverified candidate cannot
        # submit an order; the cap only protects the single-worker carrier
        # while avoiding a cold capability cache starving market coverage.
        unverified_limit = MARKET_ANALYSIS_ONLY_FALLBACK_LIMIT
        selected_order.extend(unverified_order[:unverified_limit])
        selected_order = selected_order[:target]
        selected = {symbol: feature_vectors[symbol] for symbol in selected_order}
        selected_symbols = set(selected)
        selected_states = {symbol: candidate_state(symbol) for symbol in selected_order}
        # This is a read-only cache snapshot. Only a fresh executor probe or
        # execution rejection may update capability state and its expiry.
        selected_unavailable_symbols = {
            symbol
            for symbol in selected_order
            if candidate_state(symbol) == "execution_unavailable"
        }
        self._market_analysis_only_symbols.update(selected_unavailable_symbols)
        unavailable = [
            {
                "symbol": symbol,
                "reason": self._safe_dict(facts).get("reason"),
                "error_code": self._safe_dict(facts).get("error_code"),
                "cache_hit": self._safe_dict(facts).get("cache_hit"),
                "environment_compatibility_blockers": list(
                    self._safe_dict(self._safe_dict(facts).get("environment_compatibility")).get(
                        "blockers"
                    )
                    or []
                ),
            }
            for symbol, facts in availability.items()
            if self._safe_dict(facts).get("available") is False
        ]
        analysis_only = [
            {
                "symbol": symbol,
                "reason": self._safe_dict(facts).get("reason"),
                "error_code": self._safe_dict(facts).get("error_code"),
                "cache_hit": self._safe_dict(facts).get("cache_hit"),
            }
            for symbol, facts in availability.items()
            if candidate_state(str(symbol)) == "analysis_only_execution_unverified"
        ]
        diagnostics = self._safe_dict(getattr(self, "_last_auto_feature_rank_diagnostics", None))
        diagnostics["execution_availability"] = {
            "source": "okx_private_account_and_live_execution_environment",
            "mode": selected_mode,
            "evaluated_count": int(shortlist.get("evaluated_count") or 0),
            "probed_count": int(shortlist.get("probed_count") or 0),
            "cache_hit_count": int(shortlist.get("cache_hit_count") or 0),
            "skipped_after_target_count": int(shortlist.get("skipped_after_target_count") or 0),
            "timeout": bool(shortlist.get("timeout")),
            "available_count": sum(
                self._safe_dict(facts).get("available") is True for facts in availability.values()
            ),
            "known_unavailable_count": len(unavailable_symbols.intersection(feature_vectors)),
            "known_unavailable_selected_count": len(selected_unavailable_symbols),
            "execution_verified_selected_count": sum(
                state == "execution_verified" for state in selected_states.values()
            ),
            "analysis_only_selected_count": sum(
                state == "analysis_only_execution_unverified" for state in selected_states.values()
            ),
            "analysis_only_fallback_limit": unverified_limit if unverified_order else 0,
            "analysis_only_fallback_truncated_count": max(
                len(unverified_order) - unverified_limit,
                0,
            ),
            "selected_count": len(selected),
            "target_count": target,
            "unavailable": unavailable,
            "analysis_only_execution_unverified": analysis_only,
            "background_refresh_status": dict(
                self._safe_dict(
                    getattr(self, "_market_instrument_refresh_status_by_mode", {}).get(
                        selected_mode, {}
                    )
                )
            ),
        }
        diagnostics["selected_before_execution_availability"] = int(
            diagnostics.get("selected") or len(feature_vectors)
        )
        diagnostics["selected"] = len(selected)
        diagnostics["market_symbol_limit"] = target
        ranked_sample = diagnostics.get("ranked_symbol_sample")
        if isinstance(ranked_sample, list):
            for item in ranked_sample:
                if not isinstance(item, dict):
                    continue
                symbol = str(item.get("symbol") or "")
                facts = self._safe_dict(availability.get(symbol))
                item["execution_instrument_available"] = facts.get("available") is True
                item["execution_instrument_reason"] = facts.get("reason")
                item["execution_candidate_state"] = candidate_state(symbol)
                item["analysis_only"] = (
                    candidate_state(symbol) == "analysis_only_execution_unverified"
                )
                item["selected"] = symbol in selected_symbols
                if candidate_state(symbol) == "execution_unavailable":
                    item["non_selected_reason"] = "execution_instrument_unavailable"
        diagnostics["symbols"] = [
            item
            for item in (ranked_sample or [])
            if isinstance(item, dict) and str(item.get("symbol") or "") in selected_symbols
        ]
        self._last_auto_feature_rank_diagnostics = diagnostics
        logger.info(
            "execution instrument shortlist",
            **diagnostics["execution_availability"],
        )
        return selected

    def _schedule_market_instrument_availability_refresh(
        self,
        executor: Any,
        symbols: list[str],
        *,
        target_count: int,
        mode: str,
    ) -> None:
        """Refresh private entry capability without blocking market analysis."""

        tasks = getattr(self, "_market_instrument_refresh_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._market_instrument_refresh_tasks = tasks
        key = str(mode or "paper")
        queues = getattr(self, "_market_instrument_refresh_queue_by_mode", None)
        if not isinstance(queues, dict):
            queues = {}
            self._market_instrument_refresh_queue_by_mode = queues
        pending = queues.get(key)
        if not isinstance(pending, list):
            pending = []
            queues[key] = pending
        pending_symbols = set(pending)
        overflow_count = 0
        for symbol in dict.fromkeys(str(item) for item in symbols if str(item)):
            if symbol in pending_symbols:
                continue
            if len(pending) >= MARKET_INSTRUMENT_REFRESH_QUEUE_LIMIT:
                overflow_count += 1
                continue
            pending.append(symbol)
            pending_symbols.add(symbol)
        existing = tasks.get(key)
        if isinstance(existing, asyncio.Task) and not existing.done():
            statuses = getattr(self, "_market_instrument_refresh_status_by_mode", {})
            if isinstance(statuses, dict) and isinstance(statuses.get(key), dict):
                statuses[key]["queued_count"] = len(pending)
                statuses[key]["queue_overflow_count"] = (
                    int(statuses[key].get("queue_overflow_count") or 0) + overflow_count
                )
            return

        async def refresh() -> None:
            started_at = datetime.now(UTC)
            deadline = asyncio.get_running_loop().time() + max(
                float(MARKET_INSTRUMENT_SHORTLIST_TIMEOUT_SECONDS),
                0.05,
            )
            status = {
                "status": "running",
                "started_at": started_at.isoformat(),
                "finished_at": None,
                "evaluated_count": 0,
                "verified_count": 0,
                "error": None,
                "next_retry_at": None,
                "queued_count": len(pending),
                "queue_overflow_count": overflow_count,
            }
            statuses = getattr(self, "_market_instrument_refresh_status_by_mode", {})
            if not isinstance(statuses, dict):
                statuses = {}
            statuses[key] = status
            self._market_instrument_refresh_status_by_mode = statuses
            evaluated_count = 0
            verified_count = 0
            unavailable_changed = False
            active_batch: list[str] = []

            def requeue_active_batch() -> None:
                if not active_batch:
                    return
                current_pending = queues.get(key)
                if not isinstance(current_pending, list):
                    current_pending = []
                merged_pending = list(dict.fromkeys([*active_batch, *current_pending]))
                queues[key] = merged_pending[:MARKET_INSTRUMENT_REFRESH_QUEUE_LIMIT]

            try:
                while pending:
                    batch_size = max(1, int(MARKET_INSTRUMENT_REFRESH_BATCH_SIZE))
                    active_batch = pending[:batch_size]
                    del pending[:batch_size]
                    remaining_seconds = deadline - asyncio.get_running_loop().time()
                    if remaining_seconds <= 0:
                        raise TimeoutError("market instrument refresh deadline reached")
                    batch_started_at = datetime.now(UTC)
                    async with asyncio.timeout(remaining_seconds):
                        result = await executor.entry_instrument_availability_shortlist(
                            active_batch,
                            target_count=len(active_batch),
                            concurrency=4,
                        )
                    if not isinstance(result, dict):
                        raise TypeError("market instrument refresh returned an invalid result")
                    availability = result.get("availability")
                    availability = availability if isinstance(availability, dict) else {}
                    verified = {
                        str(symbol)
                        for symbol, facts in availability.items()
                        if isinstance(facts, dict) and facts.get("available") is True
                    }
                    verified_by_mode = getattr(self, "_verified_entry_symbols_by_mode", {})
                    if not isinstance(verified_by_mode, dict):
                        verified_by_mode = {}
                    merged = set(verified_by_mode.get(key, set()) or set())
                    unavailable_rows = self._entry_unavailable_cache_for_mode(key)
                    batch_unavailable_changed = False
                    for symbol, facts in availability.items():
                        if not isinstance(facts, dict):
                            continue
                        normalized_symbol = self._normalize_position_symbol(str(symbol))
                        # A leverage lookup does not authorize an order that OKX
                        # already rejected for account compliance.
                        if is_okx_pair_compliance_restriction(
                            unavailable_rows.get(normalized_symbol)
                        ):
                            merged.discard(normalized_symbol)
                            verified.discard(str(symbol))
                            continue
                        if facts.get("available") is True:
                            negative = unavailable_rows.get(normalized_symbol)
                            if negative is not None:
                                positive_at = self._parse_datetime(facts.get("generated_at"))
                                negative_at = self._parse_datetime(
                                    negative.get("generated_at") or negative.get("cached_at")
                                )
                                # A cached or in-flight probe cannot undo a newer
                                # order-time rejection of the same instrument.
                                if positive_at is None or (
                                    negative_at is not None
                                    and min(positive_at, batch_started_at) <= negative_at
                                ):
                                    merged.discard(normalized_symbol)
                                    verified.discard(str(symbol))
                                    continue
                            merged.add(normalized_symbol)
                            batch_unavailable_changed = (
                                unavailable_rows.pop(normalized_symbol, None) is not None
                                or batch_unavailable_changed
                            )
                        else:
                            cache_ttl = entry_instrument_unavailable_cache_ttl(facts)
                            if cache_ttl is None:
                                continue
                            # A capability response revokes a previously cached
                            # execution permission. Durable failures use the long
                            # negative cache; price drift uses only the short
                            # retry-cooling window.
                            merged.discard(normalized_symbol)
                            self._remember_unavailable_entry_symbol(
                                key,
                                normalized_symbol,
                                facts,
                                persist=False,
                                ttl_seconds=cache_ttl,
                            )
                            batch_unavailable_changed = True
                    verified_by_mode[key] = merged
                    self._verified_entry_symbols_by_mode = verified_by_mode
                    unavailable_changed = unavailable_changed or batch_unavailable_changed
                    evaluated_count += int(result.get("evaluated_count") or 0)
                    verified_count += len(verified)
                    active_batch = []
                    status.update(
                        {
                            "evaluated_count": evaluated_count,
                            "verified_count": verified_count,
                            "queued_count": len(pending),
                        }
                    )
                unavailable_rows = self._entry_unavailable_cache_for_mode(key)
                if unavailable_changed:
                    self._persist_unavailable_entry_symbol_cache()
                status.update(
                    {
                        "status": "ok",
                        "finished_at": datetime.now(UTC).isoformat(),
                        "known_unavailable_count": len(unavailable_rows),
                        "queued_count": len(pending),
                    }
                )
                logger.info(
                    "background market instrument availability refresh completed",
                    mode=key,
                    evaluated_count=evaluated_count,
                    verified_count=verified_count,
                    known_unavailable_count=len(unavailable_rows),
                    queued_count=len(pending),
                )
            except asyncio.CancelledError:
                requeue_active_batch()
                raise
            except Exception as exc:
                requeue_active_batch()
                error = safe_error_text(exc, limit=220)
                status.update(
                    {
                        "status": "timeout" if isinstance(exc, TimeoutError) else "degraded",
                        "finished_at": datetime.now(UTC).isoformat(),
                        "evaluated_count": evaluated_count,
                        "verified_count": verified_count,
                        "queued_count": len(pending),
                        "error": error,
                        "next_retry_at": (datetime.now(UTC) + timedelta(seconds=30)).isoformat(),
                    }
                )
                logger.info(
                    "background market instrument availability refresh degraded",
                    mode=key,
                    error=error,
                    status=status["status"],
                    queued_count=len(pending),
                )

        task = asyncio.create_task(refresh())
        tasks[key] = task
        task.add_done_callback(_consume_task_result)

    def _market_candidate_funnel_snapshot(
        self,
        *,
        scan_symbols: list[str],
        open_position_filter: Any,
        unclaimed_filter: Any | None,
        fetch_symbols: list[str],
        feature_fetch_budget_diagnostics: dict[str, Any] | None,
        feature_vectors: dict[str, Any],
        invalid_symbols: list[str],
        market_feature_vectors_before_rank: dict[str, Any],
        market_feature_vectors_after_rank: dict[str, Any],
        market_feature_vectors_after_dedupe: dict[str, Any],
        rank_diagnostics: dict[str, Any] | None,
        analysis_budget_context: dict[str, Any],
        market_symbol_budget: int,
        run_market_analysis: bool,
        analysis_scope: str,
    ) -> dict[str, Any]:
        rank_diagnostics = self._safe_dict(rank_diagnostics)
        feature_fetch_budget = self._safe_dict(feature_fetch_budget_diagnostics)
        recent_dedupe = self._safe_dict(
            self._safe_dict(analysis_budget_context).get("recent_market_analysis_dedupe")
        )
        deferred_rotation = self._safe_dict(
            self._safe_dict(analysis_budget_context).get("market_deferred_rotation")
        )
        analysis_selection = self._safe_dict(
            self._safe_dict(analysis_budget_context).get("market_analysis_selection")
        )
        return {
            "read_only": True,
            "is_entry_gate": False,
            "funnel_version": "2026-08-17.market-candidate-funnel.v2",
            "round_id": _analysis_round_id_context.get(),
            "mode": "auto",
            "analysis_scope": analysis_scope,
            "run_market_analysis": bool(run_market_analysis),
            "scan_symbol_count": len(scan_symbols or []),
            "open_position_filtered_count": len(getattr(open_position_filter, "skipped", []) or []),
            "unclaimed_filtered_count": (
                len(getattr(unclaimed_filter, "skipped", []) or [])
                if unclaimed_filter is not None
                else 0
            ),
            "feature_fetch_requested_count": len(fetch_symbols or []),
            "feature_fetch_budget": feature_fetch_budget,
            "feature_valid_count": len(feature_vectors or {}),
            "feature_invalid_count": len(invalid_symbols or []),
            "market_feature_before_rank_count": len(market_feature_vectors_before_rank or {}),
            "market_symbol_budget": int(market_symbol_budget or 0),
            "market_observation_pool_limit": int(
                self._safe_dict(analysis_budget_context).get("market_observation_pool_limit") or 0
            ),
            "market_execution_analysis_limit": int(
                self._safe_dict(analysis_budget_context).get("market_execution_analysis_limit")
                or market_symbol_budget
                or 0
            ),
            "rank_selected_count": len(market_feature_vectors_after_rank or {}),
            "rank_tradable_candidates": rank_diagnostics.get("tradable_candidates"),
            "rank_secondary_candidates": rank_diagnostics.get("secondary_candidates"),
            "rank_total_candidates": rank_diagnostics.get("candidates"),
            "rank_underfilled": rank_diagnostics.get("rank_underfilled"),
            "rank_underfill_reason": rank_diagnostics.get("rank_underfill_reason"),
            "rank_filtered_out_candidates": rank_diagnostics.get("filtered_out_candidates"),
            "rank_filtered_out_reason_counts": rank_diagnostics.get(
                "filtered_out_reason_counts", []
            ),
            "analysis_only_selected_symbols": list(
                rank_diagnostics.get("analysis_only_selected_symbols") or []
            ),
            "execution_availability": self._safe_dict(
                rank_diagnostics.get("execution_availability")
            ),
            "execution_verified_at_final_selection_symbols": [
                item["symbol"]
                for item in analysis_selection.get("selected") or []
                if isinstance(item, dict)
                and isinstance(item.get("symbol"), str)
                and item.get("execution_verified") is True
            ],
            "rank_top_symbols": rank_diagnostics.get("symbols", []),
            "ranked_symbol_sample": rank_diagnostics.get("ranked_symbol_sample", []),
            "filtered_symbol_sample": rank_diagnostics.get("filtered_symbol_sample", []),
            "recent_analysis_dedupe_count": int(recent_dedupe.get("skipped_count") or 0),
            "recent_analysis_dedupe_symbols": recent_dedupe.get("skipped_symbols", []),
            "market_analysis_selection": analysis_selection,
            "market_deferred_rotation": deferred_rotation,
            "market_analysis_deferred": self._market_defer_snapshot(
                monitoring_active=run_market_analysis,
            ),
            "market_feature_after_dedupe_count": len(market_feature_vectors_after_dedupe or {}),
            "market_feature_after_dedupe_symbols": list(
                (market_feature_vectors_after_dedupe or {}).keys()
            )[:20],
            "analysis_budget": {
                "risk_level": self._safe_dict(analysis_budget_context).get("risk_level"),
                "market_symbol_limit": self._safe_dict(analysis_budget_context).get(
                    "market_symbol_limit"
                ),
                "position_max_groups": self._safe_dict(analysis_budget_context).get(
                    "position_max_groups"
                ),
                "budget_source": self._safe_dict(analysis_budget_context).get("budget_source"),
                "market_limit_policy": self._safe_dict(analysis_budget_context).get(
                    "market_limit_policy"
                ),
                "configured_market_symbol_limit": self._safe_dict(analysis_budget_context).get(
                    "configured_market_symbol_limit"
                ),
                "position_group_count": self._safe_dict(analysis_budget_context).get(
                    "position_group_count"
                ),
                "target_position_groups": self._safe_dict(analysis_budget_context).get(
                    "target_position_groups"
                ),
                "roster_underfilled": self._safe_dict(analysis_budget_context).get(
                    "roster_underfilled"
                ),
                "market_limit_diagnostics": self._safe_dict(analysis_budget_context).get(
                    "market_limit_diagnostics"
                ),
                "reason": self._safe_dict(analysis_budget_context).get("reason"),
            },
            "diagnostic_boundary": (
                "Read-only market candidate funnel; use it to locate scan/fetch/rank/dedupe "
                "concentration before changing any entry threshold, leverage, sizing, ML "
                "readiness, or risk veto."
            ),
        }

    def _attach_market_candidate_funnel(
        self,
        decision: DecisionOutput,
        funnel: dict[str, Any] | None,
        progress: dict[str, Any] | None = None,
    ) -> None:
        if not funnel and not progress:
            return
        raw = self._safe_dict(decision.raw_response)
        if funnel:
            raw["market_candidate_funnel"] = funnel
            if decision.is_entry:
                marker = self._market_analysis_only_marker(funnel, decision.symbol)
                if marker is not None:
                    existing_contract = self._safe_dict(raw.get("market_analysis_only_contract"))
                    raw["market_analysis_only"] = True
                    if existing_contract.get("entry_permission") is not True:
                        raw["market_analysis_only_contract"] = {
                            "selected_for_market_analysis": True,
                            "entry_permission": False,
                            "reason": marker.get("reason") or "ranker_analysis_only_fill",
                            "execution_candidate_state": marker.get("state"),
                            "round_id": funnel.get("round_id"),
                        }
        if progress:
            raw["market_analysis_progress"] = self._safe_dict(progress)
        decision.raw_response = raw

    def _market_analysis_only_marker(
        self,
        funnel: dict[str, Any],
        symbol: str,
    ) -> dict[str, Any] | None:
        """Read the round's observation-only decision from persisted funnel facts."""

        normalized = self._normalize_position_symbol(symbol)
        if not normalized:
            return None
        candidates: list[dict[str, Any]] = []
        selected_symbols = funnel.get("analysis_only_selected_symbols")
        selected_for_analysis = isinstance(selected_symbols, (list, tuple, set)) and any(
            self._normalize_position_symbol(item) == normalized for item in selected_symbols
        )
        final_verified = any(
            self._normalize_position_symbol(item) == normalized
            for item in funnel.get("execution_verified_at_final_selection_symbols") or []
        )
        availability = self._safe_dict(funnel.get("execution_availability"))
        for key in ("analysis_only_execution_unverified", "unavailable"):
            rows = availability.get(key)
            if isinstance(rows, list):
                for item in rows:
                    if not isinstance(item, dict):
                        continue
                    enriched = dict(item)
                    if key == "analysis_only_execution_unverified":
                        enriched.setdefault("analysis_only", True)
                        enriched.setdefault("execution_candidate_state", key)
                    else:
                        enriched.setdefault("analysis_only", True)
                        enriched.setdefault("execution_candidate_state", "execution_unavailable")
                    candidates.append(enriched)
        ranked_candidates: list[dict[str, Any]] = []
        for key in ("ranked_symbol_sample", "rank_top_symbols", "symbols"):
            rows = funnel.get(key)
            if isinstance(rows, list):
                ranked_candidates.extend(item for item in rows if isinstance(item, dict))
        candidates.extend(ranked_candidates)

        matching = [
            item
            for item in candidates
            if self._normalize_position_symbol(item.get("symbol")) == normalized
        ]
        for item in matching:
            state = str(item.get("execution_candidate_state") or "").strip()
            if state == "execution_unavailable":
                return {
                    "reason": item.get("reason")
                    or item.get("non_selected_reason")
                    or "ranker_analysis_only_fill",
                    "state": state,
                }
        for item in matching:
            state = str(item.get("execution_candidate_state") or "").strip()
            if state == "analysis_only_execution_unverified":
                if final_verified:
                    # Preserve the observation boundary and require the full
                    # paper contract before using the newer capability result.
                    return {
                        "reason": item.get("reason") or "ranker_analysis_only_fill",
                        "state": "execution_verified",
                    }
                return {
                    "reason": item.get("reason")
                    or item.get("non_selected_reason")
                    or "ranker_analysis_only_fill",
                    "state": state,
                }

        for item in matching:
            state = str(item.get("execution_candidate_state") or "").strip()
            is_analysis_selection = bool(
                selected_for_analysis
                or item.get("analysis_only") is True
                or item.get("selection_tier") == "analysis_only_fill"
                or item.get("non_selected_reason") == "selected_for_market_analysis_only"
            )
            if is_analysis_selection:
                return {
                    "reason": item.get("reason")
                    or item.get("non_selected_reason")
                    or "ranker_analysis_only_fill",
                    "state": (
                        "execution_verified"
                        if state == "execution_verified"
                        else "analysis_only_selection"
                    ),
                }

        if selected_for_analysis:
            return {
                "reason": "ranker_analysis_only_fill",
                "state": "analysis_only_selection",
            }
        return None

    @staticmethod
    def _market_analysis_timeout_hold(
        feature: Any,
        *,
        timeout_seconds: float,
        market_context_timings: list[dict[str, Any]],
        attempted_experts: list[str] | None = None,
    ) -> DecisionOutput:
        """Persist a neutral record when one candidate exhausts its own model slot."""

        reason = (
            "本次候选的模型分析超过独立时间上限，已记录为观望并交给后续轮次重试；"
            "本次不会开仓，也不会改变风控条件。"
        )
        symbol = str(getattr(feature, "symbol", "") or "")
        attempted = list(attempted_experts or [])
        quality_contract = build_expert_call_contract(
            expected_names=attempted,
            attempted_names=attempted,
            opinions={},
            timings=[{"name": name, "status": "timeout"} for name in attempted],
            failures=[],
        )
        quality_contract.update({"reason_code": "model_timeout", "reason": reason})
        return DecisionOutput(
            model_name=ENSEMBLE_TRADER_NAME,
            symbol=symbol,
            action=Action.HOLD,
            confidence=0.0,
            reasoning=reason,
            position_size_pct=0.0,
            suggested_leverage=1.0,
            stop_loss_pct=0.0,
            take_profit_pct=0.0,
            raw_response={
                "analysis_type": "market",
                "attempted_experts": list(attempted_experts or []),
                "expert_failures": [
                    {
                        "expert_name": name,
                        "reason": "专家协作整体超过单币种时间上限，结果未能完整落库。",
                    }
                    for name in (attempted_experts or [])
                ],
                "market_model_timeout": {
                    "isolated_to_symbol": True,
                    "expert_coordination_started": True,
                    "timeout_seconds": round(max(float(timeout_seconds), 0.0), 3),
                    "retry_later": True,
                    "retry_after_seconds": MARKET_SYMBOL_TIMEOUT_RETRY_COOLDOWN_SECONDS,
                    "production_permission": False,
                    "reason": reason,
                },
                "market_context_timings": list(market_context_timings),
                "analysis_quality_contract": quality_contract,
            },
            feature_snapshot=(feature.to_dict() if hasattr(feature, "to_dict") else {}),
        )

    @staticmethod
    def _is_market_analysis_timeout_hold(decision: DecisionOutput) -> bool:
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        timeout = raw.get("market_model_timeout")
        return bool(
            decision.is_hold
            and isinstance(timeout, dict)
            and timeout.get("isolated_to_symbol") is True
            and timeout.get("production_permission") is False
        )

    def _market_analysis_progress_snapshot(
        self,
        *,
        symbol: str,
        market_index: int,
        market_total: int,
        round_start: datetime,
        market_ai_started_at: datetime | None = None,
        strategy_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        market_ai_started_at = market_ai_started_at or round_start
        full_round_elapsed_seconds = self._round_elapsed_seconds(round_start)
        market_ai_elapsed_seconds = self._round_elapsed_seconds(market_ai_started_at)
        base_budget_seconds = self.market_round_time_budget_seconds()
        budget_seconds = self.market_round_time_budget_seconds(
            strategy_context=strategy_context,
            market_symbol_count=market_total,
        )
        start_reserve_seconds = self.market_symbol_start_reserve_seconds(
            strategy_context=strategy_context,
            market_symbol_count=market_total,
        )
        remaining_budget_seconds = max(budget_seconds - market_ai_elapsed_seconds, 0.0)
        return {
            "read_only": True,
            "is_entry_gate": False,
            "symbol": symbol,
            "processed_index": int(market_index) + 1,
            "ranked_market_symbol_count": int(market_total),
            "remaining_after_this_symbol": max(int(market_total) - int(market_index) - 1, 0),
            "round_elapsed_seconds_before_ai": round(full_round_elapsed_seconds, 3),
            "full_round_elapsed_seconds_before_ai": round(full_round_elapsed_seconds, 3),
            "market_ai_elapsed_seconds_before_symbol": round(market_ai_elapsed_seconds, 3),
            "market_round_time_budget_seconds": round(budget_seconds, 3),
            "market_symbol_start_reserve_seconds": round(start_reserve_seconds, 3),
            "market_symbol_minimum_start_budget_seconds": round(
                self.market_symbol_minimum_start_budget_seconds(),
                3,
            ),
            "remaining_market_ai_budget_seconds": round(remaining_budget_seconds, 3),
            "can_start_another_market_symbol": bool(
                remaining_budget_seconds >= start_reserve_seconds
            ),
            "base_market_round_time_budget_seconds": round(base_budget_seconds, 3),
            "market_round_time_budget_policy": (
                "portfolio_roster_underfilled_extension"
                if budget_seconds > base_budget_seconds + 1e-9
                else "base_interval_budget"
            ),
            "budget_used_ratio_before_ai": round(
                market_ai_elapsed_seconds / max(budget_seconds, 1e-6),
                6,
            ),
            "market_ai_budget_used_ratio_before_symbol": round(
                market_ai_elapsed_seconds / max(budget_seconds, 1e-6),
                6,
            ),
            "budget_clock_scope": "full_market_round",
            "runtime_stage_durations": self._stage_durations_for_scope("market"),
            "diagnostic_boundary": (
                "Read-only market AI throughput diagnostics; it explains how many ranked "
                "symbols this round can analyze before soft scheduling budget is exhausted. "
                "The scheduler budget starts at full market-round startup and includes "
                "feature discovery, shortlist, indicator hydration, context preparation, "
                "and model inference. It is not entry permission, sizing, leverage, ML readiness, "
                "or risk veto."
            ),
        }

    def _rotate_market_feature_vectors_for_deferred_coverage(
        self,
        market_feature_vectors: dict[str, Any],
        *,
        analysis_budget_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        items = list((market_feature_vectors or {}).items())
        deferred = self._market_defer_tracker().ordered_symbols()
        if len(items) <= 1 or not deferred:
            if isinstance(analysis_budget_context, dict):
                analysis_budget_context["market_deferred_rotation"] = {
                    "read_only": True,
                    "is_entry_gate": False,
                    "applied": False,
                    "deferred_symbol_count": len(deferred),
                    "reason": "no deferred market symbols available for coverage rotation",
                }
            return dict(items)

        selection_diagnostics = (
            analysis_budget_context.get("market_analysis_selection")
            if isinstance(analysis_budget_context, dict)
            else None
        )
        selection_diagnostics = (
            selection_diagnostics if isinstance(selection_diagnostics, dict) else {}
        )
        overdue_symbols = list(selection_diagnostics.get("coverage_overdue_symbols") or [])
        item_by_key = {
            self._normalize_position_symbol(symbol): (symbol, feature)
            for symbol, feature in items
            if self._normalize_position_symbol(symbol)
        }
        overdue_items: list[tuple[str, Any]] = []
        overdue_keys: set[str] = set()
        for symbol in overdue_symbols:
            key = self._normalize_position_symbol(symbol)
            if not key or key in overdue_keys or key not in item_by_key:
                continue
            overdue_keys.add(key)
            overdue_items.append(item_by_key[key])
        if overdue_items:
            remaining_items = [
                item
                for item in items
                if self._normalize_position_symbol(item[0]) not in overdue_keys
            ]
            remaining_index = {
                self._normalize_position_symbol(symbol): index
                for index, (symbol, _feature) in enumerate(remaining_items)
                if self._normalize_position_symbol(symbol)
            }
            remaining_start_key = next(
                (
                    self._normalize_position_symbol(symbol)
                    for symbol in deferred
                    if self._normalize_position_symbol(symbol) in remaining_index
                ),
                None,
            )
            if remaining_start_key is not None and remaining_index[remaining_start_key] > 0:
                start_index = remaining_index[remaining_start_key]
                remaining_items = remaining_items[start_index:] + remaining_items[:start_index]
            rotated_items = overdue_items + remaining_items
            if isinstance(analysis_budget_context, dict):
                analysis_budget_context["market_deferred_rotation"] = {
                    "read_only": True,
                    "is_entry_gate": False,
                    "applied": True,
                    "start_symbol": rotated_items[0][0],
                    "start_index": 0,
                    "ranked_symbol_count": len(items),
                    "deferred_symbol_count": len(deferred),
                    "deferred_symbols": deferred[:20],
                    "coverage_overdue_symbols": [symbol for symbol, _ in overdue_items],
                    "reason": (
                        "truly overdue coverage symbols lead the current shortlist before "
                        "ordinary deferred candidates; remaining deferred symbols retain queue "
                        "rotation so one slow symbol cannot starve other work. Entry thresholds, "
                        "sizing, leverage, ML readiness, and risk gates remain unchanged"
                    ),
                }
            return dict(rotated_items)

        normalized_index = {
            self._normalize_position_symbol(symbol): index
            for index, (symbol, _fv) in enumerate(items)
            if self._normalize_position_symbol(symbol)
        }
        start_key = None
        start_index = 0
        for deferred_symbol in deferred:
            key = self._normalize_position_symbol(deferred_symbol)
            if key in normalized_index:
                start_key = key
                start_index = normalized_index[key]
                break
        if start_key is None or start_index <= 0:
            if isinstance(analysis_budget_context, dict):
                analysis_budget_context["market_deferred_rotation"] = {
                    "read_only": True,
                    "is_entry_gate": False,
                    "applied": False,
                    "deferred_symbol_count": len(deferred),
                    "reason": (
                        "deferred symbols no longer match current shortlist"
                        if start_key is None
                        else "deferred symbol already leads current shortlist"
                    ),
                }
            return dict(items)

        rotated_items = items[start_index:] + items[:start_index]
        if isinstance(analysis_budget_context, dict):
            analysis_budget_context["market_deferred_rotation"] = {
                "read_only": True,
                "is_entry_gate": False,
                "applied": True,
                "start_symbol": rotated_items[0][0],
                "start_index": start_index,
                "ranked_symbol_count": len(items),
                "deferred_symbol_count": len(deferred),
                "deferred_symbols": deferred[:20],
                "reason": (
                    "unfinished market candidates lead the current shortlist in queue order; "
                    "repeated failures move to the tail so one slow symbol cannot starve other "
                    "candidates. Entry thresholds, sizing, leverage, ML readiness, and risk "
                    "gates remain unchanged"
                ),
            }
        return dict(rotated_items)

    def _mark_market_symbol_timeout_cooldown(
        self,
        symbol: str,
        *,
        now: datetime | None = None,
    ) -> None:
        key = self._normalize_position_symbol(symbol)
        if not key:
            return
        store = getattr(self, "_market_timeout_retry_not_before", None)
        if not isinstance(store, dict):
            store = {}
            self._market_timeout_retry_not_before = store
        current = now or datetime.now(UTC)
        store[key] = current + timedelta(seconds=MARKET_SYMBOL_TIMEOUT_RETRY_COOLDOWN_SECONDS)

    def _filter_market_symbol_timeout_cooldowns(
        self,
        feature_vectors: dict[str, Any],
        *,
        now: datetime | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        current = now or datetime.now(UTC)
        store = getattr(self, "_market_timeout_retry_not_before", None)
        if not isinstance(store, dict):
            store = {}
            self._market_timeout_retry_not_before = store
        expired = [key for key, retry_at in store.items() if retry_at <= current]
        for key in expired:
            store.pop(key, None)
        skipped = [
            symbol for symbol in feature_vectors if self._normalize_position_symbol(symbol) in store
        ]
        available = {
            symbol: feature
            for symbol, feature in feature_vectors.items()
            if self._normalize_position_symbol(symbol) not in store
        }
        return available, {
            "read_only": True,
            "is_entry_gate": False,
            "cooldown_seconds": MARKET_SYMBOL_TIMEOUT_RETRY_COOLDOWN_SECONDS,
            "skipped_count": len(skipped),
            "skipped_symbols": skipped[:50],
            "active_cooldown_count": len(store),
            "reason": (
                "A symbol whose model call timed out yields its next model slot to other "
                "ranked candidates until the retry cooldown expires. Rankings, entry "
                "thresholds, sizing, leverage, and risk vetoes are unchanged."
            ),
        }

    async def _try_claim_analysis_symbol(self, symbol: str, scope: str) -> bool:
        normalized = self._normalize_position_symbol(symbol)
        if not normalized:
            return False
        key = f"{scope}:{normalized}" if scope == "market" else normalized
        async with self._analysis_symbol_lock:
            if normalized in self._active_analysis_symbols or key in self._active_analysis_symbols:
                return False
            self._active_analysis_symbols.add(normalized)
            return True

    async def _release_analysis_symbol(self, symbol: str) -> None:
        normalized = self._normalize_position_symbol(symbol)
        if not normalized:
            return
        async with self._analysis_symbol_lock:
            self._active_analysis_symbols.discard(normalized)

    def _market_entry_task_store(self) -> dict[str, asyncio.Task]:
        tasks = getattr(self, "_market_entry_pipeline_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._market_entry_pipeline_tasks = tasks
        return tasks

    def _market_entry_pipeline_gate(self) -> asyncio.Semaphore:
        gate = getattr(self, "_market_entry_pipeline_semaphore", None)
        if not isinstance(gate, asyncio.Semaphore):
            gate = asyncio.Semaphore(MARKET_ENTRY_PIPELINE_MAX_CONCURRENCY)
            self._market_entry_pipeline_semaphore = gate
        return gate

    def _set_market_entry_pipeline_stage(self, stage: str) -> None:
        self._market_entry_pipeline_stage = str(stage or "idle")
        self._market_entry_pipeline_stage_updated_at = datetime.now(UTC)

    def _market_entry_pipeline_snapshot(self) -> dict[str, Any]:
        active_tasks = {
            symbol: task
            for symbol, task in self._market_entry_task_store().items()
            if not task.done()
        }
        updated_at = getattr(self, "_market_entry_pipeline_stage_updated_at", None)
        return {
            "active_count": len(active_tasks),
            "active_symbols": list(active_tasks)[:20],
            "queue_timeout_seconds": MARKET_ENTRY_PIPELINE_QUEUE_TIMEOUT_SECONDS,
            "single_flight": False,
            "max_concurrency": MARKET_ENTRY_PIPELINE_MAX_CONCURRENCY,
            "stage": str(getattr(self, "_market_entry_pipeline_stage", "idle") or "idle"),
            "stage_updated_at": (
                updated_at.isoformat() if isinstance(updated_at, datetime) else None
            ),
        }

    def _finalize_unsubmitted_entry_contract(
        self,
        decision: DecisionOutput,
        model_mode: str,
        reason: str,
    ) -> dict[str, Any]:
        """Close a paper entry contract whenever no order was submitted."""

        if decision.is_entry and str(model_mode or "").lower() == "paper":
            attach_risk_adjusted_trade_recommendation(
                decision,
                status="rejected",
                reason=str(reason or "entry_not_submitted"),
            )
        return self._safe_dict(decision.raw_response)

    async def _run_market_entry_pipeline(
        self,
        *,
        symbol: str,
        model_name: str,
        decision: DecisionOutput,
        decision_db_id: int | None,
        model_mode: str,
        feature_vector: Any,
        results: dict[str, Any],
        open_positions: list[dict[str, Any]],
        staged_entry_counts: dict[str, dict[Any, int]],
        strategy_mode_context: dict[str, Any] | None,
        market_regime_context: dict[str, Any] | None,
        new_pair_pause_reason: str | None,
    ) -> None:
        """Finish risk preparation and execution outside the market analysis clock."""

        try:
            await self._recheck_deferred_paper_entry_instrument(decision, model_mode)
            market_analysis_reason = self._market_analysis_only_entry_reason(
                decision,
                model_mode=model_mode,
            )
            if market_analysis_reason:
                recheck = self._safe_dict(
                    self._safe_dict(decision.raw_response).get("market_entry_instrument_recheck")
                )
                if model_mode == "paper" and recheck.get("available") is False:
                    blockers = recheck.get("environment_compatibility_blockers") or []
                    recheck_reason = (
                        recheck.get("reason") or "okx_entry_instrument_recheck_unverified"
                    )
                    if "environment_price_drift_exceeded" in blockers:
                        market_analysis_reason = (
                            "OKX 模拟盘与分析行情价格偏差超限，本次未提交订单。"
                        )
                    elif recheck_reason == "okx_entry_instrument_recheck_timeout":
                        market_analysis_reason = "OKX 模拟合约复核超时，本次未提交订单。"
                    else:
                        recheck_reason = entry_environment_reason(recheck_reason, blockers)
                        market_analysis_reason = (
                            f"OKX 模拟合约复核未通过（{recheck_reason}），本次未提交订单。"
                        )
                self._finalize_unsubmitted_entry_contract(
                    decision,
                    model_mode,
                    market_analysis_reason,
                )
                await self.market_auto_entry_processor.record_skip(
                    symbol=symbol,
                    model_name=model_name,
                    decision=decision,
                    decision_db_id=decision_db_id,
                    results=results,
                    model_mode=model_mode,
                    reason=market_analysis_reason,
                    skip_kind="market_analysis_only",
                )
                return

            await self._prepare_entry_for_hard_risk(
                decision,
                model_mode,
                open_positions,
                decision_db_id,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            reason = (
                "动态费后收益风险预算生成失败，本次 entry 失败关闭："
                f"{safe_error_text(exc, limit=160)}"
            )
            finalized_raw = self._finalize_unsubmitted_entry_contract(
                decision,
                model_mode,
                reason,
            )
            raw_response = self._annotate_candidate_selection(
                decision,
                selected=False,
                reason=reason,
            )
            if decision_db_id is not None:
                await self._mark_decision_raw_response(decision_db_id, finalized_raw)
                await self._mark_decision_raw_response(decision_db_id, raw_response)
                await self._record_and_persist_decision_stage(
                    decision_db_id,
                    decision,
                    DecisionStage.RISK_CHECK,
                    DecisionStageStatus.FAILED,
                    reason,
                    {
                        "blocker": "dynamic_entry_risk_contract_preparation",
                        "selected_for_execution": False,
                    },
                )
                await self._mark_decision_reason(decision_db_id, reason)
            self.market_decision_result_recorder.append_result(
                results=results,
                model_name=model_name,
                symbol=symbol,
                decision_or_action=decision,
                model_mode=model_mode,
                approved=False,
                execution_status="error",
                reason=reason,
            )
            return

        sizing = self._safe_dict(self._safe_dict(decision.raw_response).get("profit_risk_sizing"))
        training_capacity = self._safe_dict(sizing.get("paper_training_review_capacity"))
        training_economics = self._safe_dict(sizing.get("paper_training_order_economics"))
        training_return_blocked = "paper_training_conservative_return_not_positive" in str(
            sizing.get("reason") or ""
        ).split(",")
        if model_mode == "paper" and (
            training_capacity.get("passed") is False
            or training_return_blocked
            or training_economics.get("passed") is False
        ):
            if training_capacity.get("passed") is False:
                side_capacity_full = (
                    training_capacity.get("block_reason")
                    == "paper_training_same_side_capacity_full"
                )
                skip_kind = (
                    training_capacity.get("block_reason") or "paper_training_review_capacity_full"
                )
                reason = (
                    "同方向训练仓位已达上限，本次模拟训练信号继续用于观察。"
                    if side_capacity_full
                    else "持仓复盘名额已满，本次模拟训练信号继续用于观察。"
                )
            elif training_return_blocked:
                skip_kind = "paper_training_conservative_return_not_positive"
                reason = "模拟训练单扣除执行成本后的保守收益未转正，本次信号保留为观察。"
            else:
                skip_kind = "paper_training_order_value_below_minimum"
                reason = "模拟训练单的预计费后收益未达到最低价值，本次信号保留为观察。"
            self._finalize_unsubmitted_entry_contract(decision, model_mode, reason)
            await self.market_auto_entry_processor.record_skip(
                symbol=symbol,
                model_name=model_name,
                decision=decision,
                decision_db_id=decision_db_id,
                results=results,
                model_mode=model_mode,
                reason=reason,
                skip_kind=skip_kind,
            )
            return

        assessment = await self.market_decision_risk_assessment.assess(
            decision=decision,
            model_name=model_name,
            open_positions=open_positions,
            feature_vector=feature_vector,
            strategy_mode_context=strategy_mode_context,
        )

        if not assessment.approved:
            logger.info(
                "risk blocked decision",
                model=model_name,
                symbol=symbol,
                reason=assessment.rejection_reason,
            )
            reason = assessment.rejection_reason or "风控引擎拒绝该决策。"
            if model_mode == "paper":
                attach_risk_adjusted_trade_recommendation(
                    decision,
                    status="rejected",
                    reason=reason,
                )
            if decision_db_id is not None:
                await self._mark_decision_reason(decision_db_id, reason)
            self.market_decision_result_recorder.append_result(
                results=results,
                model_name=model_name,
                symbol=symbol,
                decision_or_action=decision,
                model_mode=model_mode,
                approved=False,
                execution_status="rejected",
                reason=reason,
            )
            if decision_db_id is not None:
                raw_response = self._annotate_candidate_selection(
                    decision,
                    selected=False,
                    reason=reason,
                )
                await self._mark_decision_raw_response(decision_db_id, raw_response)
                await self._record_and_persist_decision_stage(
                    decision_db_id,
                    decision,
                    DecisionStage.RISK_CHECK,
                    DecisionStageStatus.BLOCKED,
                    reason,
                    {
                        "blocker": "hard_risk_engine",
                        "selected_for_execution": False,
                    },
                )
                await self._mark_decision_reason(decision_db_id, reason)
            return

        executed = assessment.decision if assessment.decision else decision
        if executed is not decision and decision.raw_response and not executed.raw_response:
            executed.raw_response = decision.raw_response
            executed.feature_snapshot = executed.feature_snapshot or decision.feature_snapshot
        if model_mode == "paper":
            attach_risk_adjusted_trade_recommendation(
                executed,
                status=("adjusted_to_hold" if executed.is_hold else "approved"),
                reason=(
                    "硬风控调整后改为观望。"
                    if executed.is_hold
                    else "硬风控已确认模拟盘最终交易方案。"
                ),
            )
            if decision_db_id is not None:
                await self._mark_decision_raw_response(
                    decision_db_id,
                    executed.raw_response,
                )
        if executed.is_hold:
            executed_raw = executed.raw_response if isinstance(executed.raw_response, dict) else {}
            hold_reason = "多模型裁决结果为观望，未提交订单。"
            if decision_db_id is not None:
                if executed_raw:
                    await self._mark_decision_raw_response(decision_db_id, executed_raw)
                await self._mark_decision_reason(decision_db_id, hold_reason)
            self.market_decision_result_recorder.append_result(
                results=results,
                model_name=model_name,
                symbol=symbol,
                decision_or_action="hold",
                model_mode=model_mode,
                approved=True,
                confidence=executed.confidence,
                reason=hold_reason,
            )
            return

        if executed.is_exit:
            reason = "市场分析阶段禁止执行平仓动作；平仓只允许由持仓分析产生，本轮改为观望。"
            raw_response = executed.raw_response if isinstance(executed.raw_response, dict) else {}
            raw_response["market_exit_execution_guard"] = {
                "applied": True,
                "original_action": executed.action.value,
                "reason": "market_analysis_close_forbidden",
            }
            executed.raw_response = raw_response
            if decision_db_id is not None:
                await self._mark_decision_raw_response(decision_db_id, raw_response)
                await self._mark_decision_reason(decision_db_id, reason)
            self.market_decision_result_recorder.append_result(
                results=results,
                model_name=model_name,
                symbol=symbol,
                decision_or_action=executed,
                model_mode=model_mode,
                approved=True,
                execution_status="skipped",
                reason=reason,
            )
            return

        # A manually paused trading account is a deliberate operator command
        # and must stop submission.  Other reasons (OKX sync, stale balance,
        # risk state, or a prior round's advisory check) are revalidated at
        # the final execution boundary; blocking here would preserve stale
        # state for the whole round and recreate the no-training deadlock.
        if (
            new_pair_pause_reason
            and executed.is_entry
            and str(new_pair_pause_reason).startswith("当前执行账户已暂停投资")
        ):
            raw_response = self._annotate_candidate_selection(
                decision,
                selected=False,
                reason=new_pair_pause_reason,
            )
            if decision_db_id is not None:
                await self._mark_decision_raw_response(decision_db_id, raw_response)
                await self._mark_decision_reason(decision_db_id, new_pair_pause_reason)
            self.market_decision_result_recorder.append_result(
                results=results,
                model_name=model_name,
                symbol=symbol,
                decision_or_action=executed,
                model_mode=model_mode,
                approved=True,
                execution_status="skipped",
                reason=new_pair_pause_reason,
            )
            return

        regime_reason = self.entry_market_regime.reason(
            executed,
            strategy_mode_context or market_regime_context,
        )
        if regime_reason:
            raw_response = self._annotate_candidate_selection(
                decision,
                selected=False,
                reason=regime_reason,
            )
            if decision_db_id is not None:
                await self._mark_decision_raw_response(decision_db_id, raw_response)
                await self._mark_decision_reason(decision_db_id, regime_reason)
            self.market_decision_result_recorder.append_result(
                results=results,
                model_name=model_name,
                symbol=symbol,
                decision_or_action=executed,
                model_mode=model_mode,
                approved=True,
                execution_status="skipped",
                reason=regime_reason,
            )
            return

        await self.market_auto_entry_processor.process(
            symbol=symbol,
            model_name=model_name,
            decision=executed,
            assessment=assessment,
            decision_db_id=decision_db_id,
            results=results,
            model_mode=model_mode,
            open_positions=open_positions,
            staged_entry_counts=staged_entry_counts,
            strategy_mode_context=strategy_mode_context,
        )

    async def _run_scheduled_market_entry_pipeline(
        self,
        *,
        symbol: str,
        model_name: str,
        decision: DecisionOutput,
        decision_db_id: int | None,
        model_mode: str,
        feature_vector: Any,
        results: dict[str, Any],
        open_positions: list[dict[str, Any]],
        staged_entry_counts: dict[str, dict[Any, int]],
        strategy_mode_context: dict[str, Any] | None,
        market_regime_context: dict[str, Any] | None,
        new_pair_pause_reason: str | None,
    ) -> None:
        key = self._normalize_position_symbol(symbol)
        gate = self._market_entry_pipeline_gate()
        gate_acquired = False
        try:
            if decision_db_id is not None:
                await self._mark_decision_pending_execution(
                    decision_db_id,
                    "开仓裁决已移交执行队列，正在等待风险准备和 OKX 执行链路；市场分析继续处理后续币种。",
                )
            try:
                await asyncio.wait_for(
                    gate.acquire(),
                    timeout=MARKET_ENTRY_PIPELINE_QUEUE_TIMEOUT_SECONDS,
                )
                gate_acquired = True
            except TimeoutError:
                reason = (
                    "开仓裁决等待执行链路超过 "
                    f"{MARKET_ENTRY_PIPELINE_QUEUE_TIMEOUT_SECONDS:g} 秒，"
                    "行情与账户快照可能已经过期；"
                    "本次不提交订单，下一轮使用最新数据重新评估。"
                )
                finalized_raw = self._finalize_unsubmitted_entry_contract(
                    decision,
                    model_mode,
                    reason,
                )
                if decision_db_id is not None:
                    await self._mark_decision_raw_response(decision_db_id, finalized_raw)
                    await self._mark_decision_reason(decision_db_id, reason)
                self.market_decision_result_recorder.append_result(
                    results=results,
                    model_name=model_name,
                    symbol=symbol,
                    decision_or_action=decision,
                    model_mode=model_mode,
                    approved=True,
                    execution_status="skipped",
                    reason=reason,
                )
                return
            self._set_market_entry_pipeline_stage(f"risk_and_execution:{symbol}")
            await self._run_market_entry_pipeline(
                symbol=symbol,
                model_name=model_name,
                decision=decision,
                decision_db_id=decision_db_id,
                model_mode=model_mode,
                feature_vector=feature_vector,
                results=results,
                open_positions=open_positions,
                staged_entry_counts=staged_entry_counts,
                strategy_mode_context=strategy_mode_context,
                market_regime_context=market_regime_context,
                new_pair_pause_reason=new_pair_pause_reason,
            )
            if decision_db_id is not None:
                await self.decision_final_state_ensurer.ensure(
                    decision_db_id,
                    symbol,
                    model_name,
                    decision,
                    results,
                )
        except asyncio.CancelledError:
            reason = "开仓执行队列在服务停止时被取消，系统未把该裁决视为已成交。"
            if decision_db_id is not None:
                finalized_raw = self._finalize_unsubmitted_entry_contract(
                    decision,
                    model_mode,
                    reason,
                )
                await self._mark_decision_raw_response(decision_db_id, finalized_raw)
                await self._mark_decision_reason(decision_db_id, reason)
                await self.decision_final_state_ensurer.ensure(
                    decision_db_id,
                    symbol,
                    model_name,
                    decision,
                    results,
                )
            raise
        except Exception as exc:
            logger.exception(
                "background market entry pipeline failed",
                symbol=symbol,
                model=model_name,
                error=safe_error_text(exc),
            )
            if decision_db_id is not None:
                reason = "开仓执行队列异常中断，系统未提交或确认新的成交。"
                finalized_raw = self._finalize_unsubmitted_entry_contract(
                    decision,
                    model_mode,
                    reason,
                )
                await self._mark_decision_raw_response(decision_db_id, finalized_raw)
                await self._mark_decision_reason(
                    decision_db_id,
                    reason,
                )
                await self.decision_final_state_ensurer.ensure(
                    decision_db_id,
                    symbol,
                    model_name,
                    decision,
                    results,
                )
        finally:
            await self._release_analysis_symbol(symbol)
            current = asyncio.current_task()
            tasks = self._market_entry_task_store()
            if tasks.get(key) is current:
                tasks.pop(key, None)
            if gate_acquired:
                remaining_tasks = [task for task in tasks.values() if not task.done()]
                self._set_market_entry_pipeline_stage("queued" if remaining_tasks else "idle")
                gate.release()
            new_decisions = list(results.get("decisions") or [])
            new_executions = list(results.get("executions") or [])
            if new_decisions:
                self._recent_decisions = (self._recent_decisions + new_decisions)[-20:]
            if new_executions:
                self._recent_executions = (self._recent_executions + new_executions)[-20:]
            if new_decisions or new_executions:
                await self._publish_dashboard_update(results)

    def _schedule_market_entry_pipeline(
        self,
        *,
        symbol: str,
        model_name: str,
        decision: DecisionOutput,
        decision_db_id: int | None,
        model_mode: str,
        feature_vector: Any,
        open_positions: list[dict[str, Any]],
        staged_entry_counts: dict[str, dict[Any, int]],
        strategy_mode_context: dict[str, Any] | None,
        market_regime_context: dict[str, Any] | None,
        new_pair_pause_reason: str | None,
    ) -> bool:
        key = self._normalize_position_symbol(symbol)
        tasks = self._market_entry_task_store()
        existing = tasks.get(key)
        if existing is not None and not existing.done():
            return False
        background_results: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "status": "ok",
            "decisions": [],
            "executions": [],
            "warnings": [],
        }
        task = asyncio.create_task(
            self._run_scheduled_market_entry_pipeline(
                symbol=symbol,
                model_name=model_name,
                decision=decision,
                decision_db_id=decision_db_id,
                model_mode=model_mode,
                feature_vector=feature_vector,
                results=background_results,
                open_positions=open_positions,
                staged_entry_counts=staged_entry_counts,
                strategy_mode_context=strategy_mode_context,
                market_regime_context=market_regime_context,
                new_pair_pause_reason=new_pair_pause_reason,
            )
        )
        tasks[key] = task
        task.add_done_callback(_consume_task_result)
        return True

    async def initialize(self) -> None:
        """Initialize models, executors, and connections."""
        cooldown_history_prewarm = asyncio.create_task(
            self._ensure_market_analysis_selection_history(wait_until_ready=True)
        )
        cooldown_history_prewarm.add_done_callback(_consume_task_result)
        await self.models.initialize_all()
        self.paper_executor = None

        # Initialize OKX demo/live connections for balance sync, position checks,
        # and actual order execution. Paper mode means OKX demo trading, not a
        # local fake fill.
        paper_executor = OKXExecutor(mode="paper", load_markets_on_initialize=False)
        try:
            await paper_executor.initialize()
            self._okx_paper = paper_executor
            logger.info("okx paper executor initialized")
        except Exception as e:
            logger.warning("okx paper executor init failed", error=safe_error_text(e))
            self._okx_paper = None
        self._okx_live = None
        if self._has_live_models():
            live_executor = OKXExecutor(mode="live", load_markets_on_initialize=False)
            try:
                await live_executor.initialize()
                self._okx_live = live_executor
                logger.info("okx live executor initialized")
            except Exception as e:
                logger.warning("okx live executor init failed", error=safe_error_text(e))

        # Restore decision/trade counters from DB
        async with get_session_ctx() as session:
            from sqlalchemy import func, select

            from models.decision import AIDecision
            from models.trade import Order

            dec_count = await session.execute(select(func.count(AIDecision.id)))
            self._decision_count = dec_count.scalar() or 0
            trade_count = await session.execute(
                select(func.count(Order.id)).where(
                    Order.status == OrderStatus.FILLED.value,
                    Order.exchange_order_id.is_not(None),
                    Order.exchange_order_id != "",
                )
            )
            self._trade_count = trade_count.scalar() or 0

        try:
            await cooldown_history_prewarm
            current_mode = mode_manager.mode.value
            policy = self._market_analysis_selector_policy()
            if (
                policy.history_loaded
                and self._market_analysis_selection_history_mode == current_mode
            ):
                logger.info(
                    "market analysis cooldown history prewarmed",
                    mode=current_mode,
                )
            else:
                logger.warning(
                    "market analysis cooldown history prewarm completed without ready history",
                    mode=current_mode,
                )
        except Exception as exc:
            logger.warning(
                "market analysis cooldown history prewarm failed",
                error=safe_error_text(exc),
            )

        try:
            await asyncio.wait_for(
                self.expert_memory_service.backfill_trade_reflections(mode_manager.mode.value),
                timeout=TRADING_STARTUP_BACKFILL_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            # Reflection backfill is maintenance only. A slow or oversized
            # historical read must never prevent trading loops and heartbeat
            # tasks from starting. Queue the same idempotent worker so a
            # restart cannot leave the dashboard at zero indefinitely.
            logger.warning(
                "trade reflection backfill deferred after startup timeout",
                timeout_seconds=TRADING_STARTUP_BACKFILL_TIMEOUT_SECONDS,
            )
            self._schedule_authoritative_outcome_feedback(
                mode_manager.mode.value,
                changed_count=0,
            )
        await self._prime_strategy_context_performance_snapshot(mode_manager.mode.value)

        # Subscribe to mode changes to reinitialize LLM agent
        mode_manager.subscribe(self._on_mode_changed)

        logger.info("trading service initialized")

    async def run_once(self, analysis_scope: str = "full") -> dict[str, Any]:
        """Execute one iteration of the trading loop.

        Returns a summary dict for runtime observers.

        The market loop applies the same budget policy to the first and later
        symbols: ``if budget_defer_reason is not None:`` and
        ``market_symbol_model_start_defer_reason`` are the single deferral
        contract used by the scheduler.
        """
        settings.refresh_runtime_env()
        if not self._running:
            return {"status": "stopped"}
        analysis_scope = (
            analysis_scope if analysis_scope in {"full", "market", "position"} else "full"
        )
        run_market_analysis = analysis_scope in {"full", "market"}
        run_position_analysis = analysis_scope in {"full", "position"}
        account_pause_reason = ""
        if mode_manager.is_paused:
            account_pause_reason = (
                "当前执行账户已暂停投资：停止新开仓和新订单提交，已有仓位继续复盘直到触发正常平仓。"
            )
        new_pair_market_pause_applied = False
        round_start = datetime.now(UTC)
        round_id = f"{analysis_scope}:{round_start.strftime('%Y%m%dT%H%M%S.%fZ')}"
        round_deadline_monotonic: float | None = None
        if analysis_scope == "position":
            round_deadline_monotonic = (
                asyncio.get_running_loop().time() + self.position_round_work_budget_seconds()
            )
        results: dict[str, Any] = {
            "status": "ok",
            "mode": mode_manager.mode.value,
            "analysis_scope": analysis_scope,
            "entry_paused": bool(account_pause_reason),
            "entry_pause_reason": account_pause_reason or None,
            "market_analysis_paused": False,
            "market_analysis_pause_reason": None,
            "timestamp": round_start.isoformat(),
            "round_id": round_id,
            "symbols_processed": 0,
            "decisions": [],
            "executions": [],
            "warnings": [],
        }
        round_decision_ids: set[int] = set()
        round_decisions: dict[int, DecisionOutput] = {}
        claimed_analysis_symbols: list[str] = []
        claimed_symbol_keys: set[str] = set()
        published_dashboard_update = False
        feature_fetch_budget_diagnostics: dict[str, Any] = {}
        rank_diagnostics_snapshot: dict[str, Any] = {}
        scope_token = _analysis_scope_context.set(analysis_scope)
        round_id_token = _analysis_round_id_context.set(round_id)
        self._start_runtime_round(analysis_scope, round_start)
        self._set_loop_stage("starting")

        try:
            self._set_loop_stage("shadow_backtests")
            await self._update_shadow_backtests_for_round(
                analysis_scope=analysis_scope,
                results=results,
            )
            self._set_loop_stage("stale_entry_maintenance")
            await self._update_stale_entry_candidates_for_round(results=results)

            # 0. Refresh per-model execution mode mapping from current config
            self._refresh_model_modes()
            self._set_loop_stage("sync_exchange_positions")
            if self._should_run_full_reconciliation_at_round_start(analysis_scope):
                await self.okx_sync_service.reconcile_positions(
                    f"{analysis_scope} round start",
                    timeout_seconds=self.round_start_reconcile_timeout_seconds(),
                    lock_wait_seconds=0.35,
                )
            else:
                logger.debug(
                    "market-only round skips full OKX reconciliation at start",
                    scope=analysis_scope,
                )
            self._set_loop_stage("load_open_positions")
            open_positions = await self._open_positions_context_for_round(analysis_scope)
            if self._should_recover_pending_exits_for_scope(analysis_scope):
                self._set_loop_stage("recover_pending_exits")
                await self._recover_pending_exit_decisions(
                    results,
                    open_positions,
                    round_decision_ids,
                )
            else:
                results.setdefault("pending_exit_recovery", {})["market_round_skipped"] = {
                    "read_only": True,
                    "is_entry_gate": False,
                    "reason": (
                        "market-only 开仓扫描不执行 pending exit 恢复；该恢复任务由 position/full "
                        "轮处理，避免平仓补偿任务阻塞开仓候选扫描。"
                    ),
                }
            self._set_loop_stage("new_pair_pause_check")
            new_pair_pause_reason = await self._new_pair_analysis_pause_reason(
                ENSEMBLE_TRADER_NAME,
                open_positions=open_positions,
                allow_background_refresh=analysis_scope == "market",
            )
            # A stale/failed private-position refresh must remain a hard
            # execution gate, but it must not erase market observations,
            # shadow labels, or training data.  The final execution boundary
            # rechecks the authoritative state immediately before submit.
            market_analysis_pause_reason = self._market_analysis_pause_reason(
                new_pair_pause_reason,
                run_market_analysis=run_market_analysis,
            )
            sync_pause_is_advisory = bool(
                new_pair_pause_reason and market_analysis_pause_reason is None
            )
            if sync_pause_is_advisory:
                market_analysis_pause_reason = None
                logger.warning(
                    "OKX sync issue is execution-only for market observation",
                    reason=new_pair_pause_reason,
                    scope=analysis_scope,
                )
            self._set_loop_stage("record_new_pair_pause_state")
            entry_pause_reason = account_pause_reason or new_pair_pause_reason
            await self._record_new_pair_pause_state(
                ENSEMBLE_TRADER_NAME,
                market_analysis_pause_reason,
            )
            await self._record_entry_pause_state(ENSEMBLE_TRADER_NAME, entry_pause_reason)
            results["entry_paused"] = bool(entry_pause_reason)
            results["entry_pause_reason"] = entry_pause_reason or None
            results["market_analysis_paused"] = bool(market_analysis_pause_reason)
            results["market_analysis_pause_reason"] = market_analysis_pause_reason or None
            results["market_analysis_entry_advisory_pause"] = (
                new_pair_pause_reason if sync_pause_is_advisory else None
            )
            if market_analysis_pause_reason and run_market_analysis:
                new_pair_market_pause_applied = True
                logger.warning(
                    "new-pair market analysis paused; existing-position review remains active",
                    reason=market_analysis_pause_reason,
                    scope=analysis_scope,
                    open_positions=len(open_positions or []),
                )
                results["warnings"].append(
                    {
                        "model": ENSEMBLE_TRADER_NAME,
                        "symbol": "ALL",
                        "warning": market_analysis_pause_reason,
                    }
                )
                # The account guard is only meant to stop opening new symbols.
                # Existing positions still need SL/TP enforcement and AI review.
                run_market_analysis = False
            if account_pause_reason:
                results["warnings"].append(
                    {
                        "model": ENSEMBLE_TRADER_NAME,
                        "symbol": "ALL",
                        "warning": account_pause_reason,
                    }
                )

            # 1. Discover the bounded automatic market universe.
            self._set_loop_stage("select_symbols")
            if market_analysis_pause_reason:
                scan_symbols = []
            else:
                try:
                    available = await asyncio.wait_for(
                        self.data_service.get_available_symbols(),
                        timeout=MARKET_SYMBOL_DISCOVERY_TIMEOUT_SECONDS,
                    )
                    limit = max(1, int(settings.auto_scan_symbol_limit))
                    pool_limit = min(
                        len(available),
                        max(
                            limit,
                            limit * AUTO_SCAN_ROTATION_POOL_MULTIPLIER,
                            AUTO_SCAN_ROTATION_POOL_MIN,
                            30,
                        ),
                    )
                    scan_symbols = self._market_scan_pool_symbols(
                        available,
                        pool_limit=pool_limit,
                    )
                except Exception:
                    limit = max(1, int(settings.auto_scan_symbol_limit))
                    pool_limit = limit
                    scan_symbols = list(settings.symbols)
                logger.info(
                    "auto scan",
                    symbol_count=len(scan_symbols),
                    limit=settings.auto_scan_symbol_limit,
                    candidate_pool=pool_limit,
                )
            position_scan_symbols = (
                sorted(self.entry_symbol_universe.open_position_symbol_keys(open_positions))
                if run_position_analysis
                else []
            )
            market_scan_symbols = self.entry_symbol_universe.dedupe_symbols(scan_symbols)
            open_position_filter = self.entry_symbol_universe.filter_open_position_market_symbols(
                market_scan_symbols,
                open_positions,
            )
            market_scan_symbols = open_position_filter.symbols
            if open_position_filter.skipped:
                logger.info(
                    "skipping open-position symbols from market analysis",
                    count=len(open_position_filter.skipped),
                    symbols=open_position_filter.skipped[:10],
                )
            if run_market_analysis:
                self._market_defer_tracker().retain(market_scan_symbols)
                async with self._analysis_symbol_lock:
                    active_analysis_symbols = set(self._active_analysis_symbols)
                unclaimed_filter = self.entry_symbol_universe.filter_unclaimed_market_symbols(
                    market_scan_symbols,
                    active_analysis_symbols,
                )
                market_scan_symbols = unclaimed_filter.symbols
                if unclaimed_filter.skipped:
                    self._market_defer_tracker().defer_many(
                        unclaimed_filter.skipped,
                        "analysis_claim_conflict",
                    )
                    logger.info(
                        "skipping symbols already under position/market analysis",
                        count=len(unclaimed_filter.skipped),
                        symbols=unclaimed_filter.skipped[:10],
                    )
            else:
                market_scan_symbols = []

            fetch_symbols = self.entry_symbol_universe.dedupe_symbols(
                [
                    *market_scan_symbols,
                    *position_scan_symbols,
                ]
            )
            if run_market_analysis:
                fetch_symbols = self._budget_auto_scan_feature_symbols(
                    fetch_symbols,
                    position_scan_symbols,
                    configured_limit=max(1, int(settings.auto_scan_symbol_limit)),
                )
                feature_fetch_budget_diagnostics = self._safe_dict(
                    getattr(self, "_last_auto_feature_fetch_budget_diagnostics", None)
                )
                # The discovery pool is intentionally broad, but complete
                # feature snapshots are expensive (klines, indicators,
                # derivatives and native consistency checks).  Keep the
                # runtime fetch set bounded independently from the discovery
                # diagnostics so a stale/default pool cannot fan out into
                # dozens of concurrent snapshots and exhaust the paper
                # trading process.  Open-position symbols always win this
                # budget because position review is a separate safety path.
                configured_market_limit = max(1, int(settings.auto_scan_symbol_limit))
                runtime_market_fetch_limit = self._runtime_market_fetch_limit(
                    configured_market_limit,
                    feature_fetch_budget_diagnostics,
                )
                position_keys = {
                    self._normalize_position_symbol(symbol)
                    for symbol in position_scan_symbols
                    if self._normalize_position_symbol(symbol)
                }
                position_fetch_symbols = [
                    symbol
                    for symbol in fetch_symbols
                    if self._normalize_position_symbol(symbol) in position_keys
                ]
                market_fetch_symbols = [
                    symbol
                    for symbol in fetch_symbols
                    if self._normalize_position_symbol(symbol) not in position_keys
                ]
                if len(market_fetch_symbols) > runtime_market_fetch_limit:
                    fetch_symbols = self.entry_symbol_universe.dedupe_symbols(
                        [
                            *position_fetch_symbols,
                            *market_fetch_symbols[:runtime_market_fetch_limit],
                        ]
                    )
                    feature_fetch_budget_diagnostics.update(
                        {
                            "runtime_fetch_cap_applied": True,
                            "runtime_market_fetch_limit": int(runtime_market_fetch_limit),
                            "runtime_market_fetch_omitted_count": max(
                                len(market_fetch_symbols) - runtime_market_fetch_limit,
                                0,
                            ),
                            "runtime_cap_reason": (
                                "aligned with the bounded rotating feature-fetch pool; "
                                "deferred market symbols remain in the broader discovery universe"
                            ),
                            "selected_market_feature_fetch_count": int(runtime_market_fetch_limit),
                            "selected_total_feature_fetch_count": len(fetch_symbols),
                        }
                    )
                    self._last_auto_feature_fetch_budget_diagnostics = dict(
                        feature_fetch_budget_diagnostics
                    )
                    logger.info(
                        "auto scan runtime feature fetch cap applied",
                        configured_market_limit=configured_market_limit,
                        selected_market=len(market_fetch_symbols[:runtime_market_fetch_limit]),
                        omitted_market=len(market_fetch_symbols) - runtime_market_fetch_limit,
                        selected_total=len(fetch_symbols),
                    )
            unclaimed_filter_for_funnel = unclaimed_filter if run_market_analysis else None
            if not fetch_symbols:
                diagnostics = {
                    "scan_symbol_count": len(scan_symbols or []),
                    "scan_symbol_sample": list(scan_symbols or [])[:10],
                    "market_scan_after_normalize": len(market_scan_symbols),
                    "open_position_filtered_count": len(open_position_filter.skipped),
                    "open_position_filtered_sample": open_position_filter.skipped[:10],
                    "unclaimed_filtered_count": (
                        len(unclaimed_filter.skipped) if run_market_analysis else 0
                    ),
                    "unclaimed_filtered_sample": (
                        unclaimed_filter.skipped[:10] if run_market_analysis else []
                    ),
                    "position_scan_symbol_count": len(position_scan_symbols),
                    "run_market_analysis": run_market_analysis,
                    "run_position_analysis": run_position_analysis,
                    "active_analysis_symbols_sample": (
                        sorted(active_analysis_symbols)[:10] if run_market_analysis else []
                    ),
                    "new_pair_pause_reason": new_pair_pause_reason,
                    "market_analysis_pause_reason": market_analysis_pause_reason,
                    "market_analysis_entry_advisory_pause": (
                        new_pair_pause_reason if sync_pause_is_advisory else None
                    ),
                    "entry_pause_reason": entry_pause_reason,
                    "account_paused": bool(account_pause_reason),
                }
                results["scan_filter_diagnostics"] = diagnostics
                if new_pair_market_pause_applied and not run_position_analysis:
                    logger.info(
                        "market analysis skipped because new-pair pause is active",
                        reason=new_pair_pause_reason,
                        **diagnostics,
                    )
                elif open_positions and run_position_analysis:
                    logger.warning(
                        "no feature symbols available for open-position review",
                        **diagnostics,
                    )
                else:
                    logger.warning("all scan symbols skipped before AI analysis", **diagnostics)
                return results

            # 2. Get feature vectors for target symbols (parallel, with concurrency limit)
            self._set_loop_stage("fetch_features")
            feature_vectors = {}
            sem = asyncio.Semaphore(max(1, int(AUTO_SCAN_FEATURE_FETCH_CONCURRENCY)))
            feature_timeout = max(1.0, float(AUTO_SCAN_FEATURE_FETCH_TIMEOUT_SECONDS))

            async def fetch_fv(sym):
                async with sem:
                    try:
                        feature_options = self._market_feature_fetch_options(
                            run_market_analysis=run_market_analysis,
                            run_position_analysis=run_position_analysis,
                        )
                        return sym, await asyncio.wait_for(
                            self._get_feature_vector_snapshot(
                                sym,
                                wait_for_sentiment=False,
                                **feature_options,
                            ),
                            timeout=feature_timeout,
                        )
                    except TimeoutError:
                        logger.warning(
                            "feature vector timed out",
                            symbol=sym,
                            timeout_seconds=feature_timeout,
                        )
                        return sym, None
                    except Exception as e:
                        logger.warning(
                            "feature vector failed",
                            symbol=sym,
                            error=safe_error_text(e),
                        )
                        return sym, None

            tasks = [asyncio.create_task(fetch_fv(s)) for s in fetch_symbols]
            batch_timeout = _feature_fetch_batch_timeout_seconds(
                feature_timeout=feature_timeout,
                total_count=len(fetch_symbols),
                concurrency=AUTO_SCAN_FEATURE_FETCH_CONCURRENCY,
            )
            batch_timeout = min(
                batch_timeout,
                max(8.0, float(settings.decision_interval_seconds) * 0.80),
            )
            early_timeout = min(
                batch_timeout,
                max(
                    feature_timeout + 1.0,
                    float(settings.decision_interval_seconds or 0.0) * 0.25,
                ),
            )
            feature_fetch_started = asyncio.get_running_loop().time()
            done, pending = await asyncio.wait(tasks, timeout=early_timeout)
            fv_results = []
            for task in done:
                try:
                    fv_results.append(task.result())
                except asyncio.CancelledError:
                    continue
                except Exception as exc:
                    logger.warning(
                        "feature vector task failed after early wait",
                        error=safe_error_text(exc),
                    )
            early_valid_count = sum(
                1
                for _symbol, fv in fv_results
                if fv is not None and self._is_valid_feature_vector(fv)
            )
            early_quorum_met, early_quorum_diagnostics = self._auto_scan_feature_fetch_early_quorum(
                completed_valid_count=early_valid_count,
                total_fetch_count=len(fetch_symbols),
                configured_limit=max(1, int(settings.auto_scan_symbol_limit)),
                run_market_analysis=run_market_analysis,
                run_position_analysis=run_position_analysis,
                feature_fetch_budget_diagnostics=feature_fetch_budget_diagnostics,
            )
            early_quorum_diagnostics.update(
                {
                    "early_wait_seconds": round(
                        asyncio.get_running_loop().time() - feature_fetch_started,
                        3,
                    ),
                    "early_timeout_seconds": round(early_timeout, 3),
                    "batch_timeout_seconds": round(batch_timeout, 3),
                    "pending_after_early_wait": len(pending),
                }
            )
            if pending and not early_quorum_met:
                remaining_timeout = max(
                    batch_timeout - (asyncio.get_running_loop().time() - feature_fetch_started),
                    0.0,
                )
                more_done, pending = await asyncio.wait(pending, timeout=remaining_timeout)
                for task in more_done:
                    try:
                        fv_results.append(task.result())
                    except asyncio.CancelledError:
                        continue
                    except Exception as exc:
                        logger.warning(
                            "feature vector task failed after batch wait",
                            error=safe_error_text(exc),
                        )
            feature_fetch_budget_diagnostics.update(
                {
                    "early_quorum": early_quorum_diagnostics,
                    "early_quorum_cancelled_pending": bool(pending and early_quorum_met),
                }
            )
            self._last_auto_feature_fetch_budget_diagnostics = dict(
                feature_fetch_budget_diagnostics
            )
            results["feature_fetch_early_quorum"] = early_quorum_diagnostics
            if pending:
                await drain_cancelled_tasks(pending)
                if early_quorum_met:
                    logger.info(
                        "feature vector early quorum reached; cancelling slow sources",
                        symbol_count=len(fetch_symbols),
                        completed=len(tasks) - len(pending),
                        pending=len(pending),
                        early_quorum=early_quorum_diagnostics,
                    )
                elif not early_quorum_met:
                    logger.warning(
                        "feature vector batch reached time budget; cancelling slow sources",
                        symbol_count=len(fetch_symbols),
                        completed=len(tasks) - len(pending),
                        pending=len(pending),
                        timeout_seconds=round(batch_timeout, 3),
                        early_quorum_met=early_quorum_met,
                    )
                results.setdefault("warnings", []).append(
                    {
                        "model": ENSEMBLE_TRADER_NAME,
                        "symbol": "ALL",
                        "warning": ("本轮行情特征批量拉取超时，系统已跳过剩余候选并进入下一轮。"),
                    }
                )
            fetched_by_key = {
                self._normalize_position_symbol(symbol): fv
                for symbol, fv in fv_results
                if self._normalize_position_symbol(symbol)
            }
            market_fetch_keys = {
                self._normalize_position_symbol(symbol)
                for symbol in market_scan_symbols
                if self._normalize_position_symbol(symbol)
            }
            unavailable_market_features = [
                symbol
                for symbol in fetch_symbols
                if self._normalize_position_symbol(symbol) in market_fetch_keys
                and not self._is_valid_feature_vector(
                    fetched_by_key.get(self._normalize_position_symbol(symbol))
                )
            ]
            if unavailable_market_features:
                self._market_defer_tracker().defer_many(
                    unavailable_market_features,
                    "feature_unavailable",
                )
            results["market_feature_retries"] = {
                "read_only": True,
                "is_entry_gate": False,
                "count": len(unavailable_market_features),
                "symbols": unavailable_market_features[:50],
            }
            feature_vectors = {s: fv for s, fv in fv_results if fv is not None}
            invalid_symbols = [
                s for s, fv in feature_vectors.items() if not self._is_valid_feature_vector(fv)
            ]
            if invalid_symbols:
                logger.warning(
                    "skipping invalid feature vectors before AI",
                    count=len(invalid_symbols),
                    symbols=invalid_symbols[:10],
                )
                feature_vectors = {
                    s: fv for s, fv in feature_vectors.items() if self._is_valid_feature_vector(fv)
                }

            recovery_sem = asyncio.Semaphore(2)

            async def recover_feature_vector(sym: str) -> tuple[str, Any | None]:
                async with recovery_sem:
                    try:
                        recovered = await asyncio.wait_for(
                            self._get_feature_vector_snapshot(
                                sym,
                                wait_for_sentiment=False,
                                block_on_remote_ticker=True,
                                block_on_remote_indicators=False,
                                block_on_remote_derivatives=False,
                                allow_cached_indicator_build=True,
                                allow_indicator_background_refresh=True,
                                allow_derivatives_background_refresh=True,
                                prioritize_native_market_data=True,
                            ),
                            timeout=max(
                                1.0,
                                float(AUTO_SCAN_FEATURE_FETCH_TIMEOUT_SECONDS),
                            ),
                        )
                    except Exception as exc:
                        logger.warning(
                            "market feature recovery failed",
                            symbol=sym,
                            error=safe_error_text(exc),
                        )
                        return sym, None
                    return (
                        sym,
                        recovered if self._is_valid_feature_vector(recovered) else None,
                    )

            async def recover_feature_rows(symbols: list[str]) -> dict[str, Any]:
                if not symbols:
                    return {}
                recovered_rows = await asyncio.gather(
                    *(recover_feature_vector(sym) for sym in symbols)
                )
                return {sym: fv for sym, fv in recovered_rows if fv is not None}

            if run_market_analysis and unavailable_market_features:
                # A partial cache hit must not strand every cache miss until
                # the next scheduler round. Recover a small rotating slice
                # through the bounded native route while retaining the larger
                # discovery pool for later rounds.
                recovery_limit = min(
                    len(unavailable_market_features),
                    max(4, min(8, int(settings.auto_scan_symbol_limit or 8))),
                )
                recovery_symbols = unavailable_market_features[:recovery_limit]
                recovered_features = await recover_feature_rows(recovery_symbols)
                feature_vectors.update(recovered_features)
                for recovered_symbol in recovered_features:
                    self._market_defer_tracker().complete(recovered_symbol)
                results["market_feature_recovery"] = {
                    "read_only": True,
                    "is_entry_gate": False,
                    "attempted_count": len(recovery_symbols),
                    "recovered_count": len(recovered_features),
                    "symbols": recovery_symbols,
                    "source": "bounded_native_market_rest_partial",
                }

            if not feature_vectors:
                # The websocket ticker stream is an optimization, not the
                # market-analysis authority.  When it is disconnected or its
                # cache is incomplete, the cache-only discovery pass can
                # otherwise return an empty batch and leave the market loop
                # producing no decisions for hours.  Recover a small rotating
                # slice through the bounded native REST gate.  This is still
                # observation-only; the entry pipeline performs its own
                # authoritative pre-order market-fact check.
                if run_market_analysis and market_scan_symbols:
                    recovery_limit = min(
                        len(market_scan_symbols),
                        max(4, min(8, int(settings.auto_scan_symbol_limit or 8))),
                    )
                    recovery_symbols = list(market_scan_symbols[:recovery_limit])
                    feature_vectors = await recover_feature_rows(recovery_symbols)
                    for recovered_symbol in feature_vectors:
                        self._market_defer_tracker().complete(recovered_symbol)
                    results["market_feature_recovery"] = {
                        "read_only": True,
                        "is_entry_gate": False,
                        "attempted_count": len(recovery_symbols),
                        "recovered_count": len(feature_vectors),
                        "symbols": recovery_symbols,
                        "source": "bounded_native_market_rest",
                    }
                    if feature_vectors:
                        logger.warning(
                            "market feature cache empty; recovered bounded REST slice",
                            attempted=len(recovery_symbols),
                            recovered=len(feature_vectors),
                        )

            if not feature_vectors:
                logger.warning("no feature vectors available")
                return results

            self._set_loop_stage("build_strategy_context")
            self._last_auto_feature_rank_diagnostics = {}
            market_scan_keys = {
                self._normalize_position_symbol(s)
                for s in market_scan_symbols
                if self._normalize_position_symbol(s)
            }
            market_feature_vectors = {
                s: fv
                for s, fv in feature_vectors.items()
                if self._normalize_position_symbol(s) in market_scan_keys
            }

            if not run_market_analysis:
                market_feature_vectors = {}
            market_feature_vectors_before_rank = dict(market_feature_vectors)
            market_feature_vectors_after_rank = dict(market_feature_vectors)
            base_market_limit = max(1, int(settings.auto_scan_symbol_limit))
            market_regime_context = self._market_regime_context(
                market_feature_vectors or feature_vectors
            )
            strategy_mode_context = await self._strategy_mode_context(
                self._get_model_execution_mode(ENSEMBLE_TRADER_NAME),
                market_regime_context,
                open_positions,
            )
            strategy_mode_context["portfolio_correlation"] = build_portfolio_correlation_context(
                feature_vectors, open_positions
            )
            analysis_budget_context = self._position_review_budget_context(
                open_positions,
                feature_vectors,
                base_market_limit=base_market_limit,
                run_position_analysis=run_position_analysis,
                run_market_analysis=run_market_analysis,
                new_pair_pause_reason=market_analysis_pause_reason,
                strategy_context=strategy_mode_context,
            )
            analysis_budget_context["analysis_scope"] = analysis_scope
            market_symbol_budget = int(analysis_budget_context.get("market_symbol_limit") or 0)
            unresolved_market_keys: set[str] = set()
            if run_market_analysis and market_feature_vectors:
                if market_symbol_budget <= 0:
                    self._market_defer_tracker().defer_many(
                        market_feature_vectors,
                        "market_budget_unavailable",
                    )
                    unresolved_market_keys.update(
                        self._normalize_position_symbol(symbol)
                        for symbol in market_feature_vectors
                        if self._normalize_position_symbol(symbol)
                    )
                    market_feature_vectors = {}
                    market_feature_vectors_after_rank = {}
                else:
                    model_mode = self._get_model_execution_mode(ENSEMBLE_TRADER_NAME)
                    rank_limit = len(market_feature_vectors)
                    self._set_loop_stage("market_ranking")
                    market_feature_vectors = self._rank_auto_feature_vectors(
                        market_feature_vectors, rank_limit
                    )
                    availability_target = (
                        self._market_analysis_selector_policy().candidate_pool_limit(
                            market_symbol_budget,
                            len(market_feature_vectors),
                        )
                    )
                    analysis_budget_context["market_observation_pool_limit"] = int(
                        availability_target
                    )
                    analysis_budget_context["market_execution_analysis_limit"] = int(
                        market_symbol_budget
                    )
                    self._set_loop_stage("instrument_shortlist")
                    market_feature_vectors = await self._filter_entry_instrument_shortlist(
                        market_feature_vectors,
                        availability_target,
                        model_mode,
                    )
                    rank_diagnostics_snapshot = self._safe_dict(
                        getattr(self, "_last_auto_feature_rank_diagnostics", None)
                    )
                    market_feature_vectors_after_rank = dict(market_feature_vectors)
            if run_market_analysis and market_feature_vectors:
                self._set_loop_stage("indicator_prewarm_queue")
                coverage_priority_symbols = (
                    self._market_analysis_selector_policy().coverage_priority_symbols(
                        market_feature_vectors,
                        now=datetime.now(UTC),
                    )
                )
                prewarm_symbols = self._prioritize_market_indicator_prewarm_symbols(
                    self._market_indicator_prewarm_symbols(market_feature_vectors),
                    feature_vectors=market_feature_vectors,
                )
                coverage_priority_prewarm_symbols = self._market_coverage_priority_prewarm_symbols(
                    coverage_priority_symbols,
                    prewarm_symbols,
                )
                coverage_priority_retry = (
                    await self._prewarm_market_candidate_indicators(
                        coverage_priority_prewarm_symbols,
                        background=False,
                    )
                    if coverage_priority_prewarm_symbols
                    else {
                        "status": "skipped",
                        "requested_count": 0,
                        "available_count": 0,
                        "unavailable_symbols": [],
                        "is_entry_permission": False,
                        "changes_trading_thresholds": False,
                    }
                )
                market_indicator_prewarm = self._queue_market_candidate_indicator_prewarm(
                    prewarm_symbols,
                    priority_symbols=coverage_priority_symbols,
                )
                market_indicator_prewarm["already_ready_count"] = len(market_feature_vectors) - len(
                    prewarm_symbols
                )
                market_indicator_prewarm["coverage_priority_retry"] = coverage_priority_retry
            else:
                market_indicator_prewarm = {
                    "status": "skipped",
                    "requested_count": 0,
                    "available_count": 0,
                    "unavailable_symbols": [],
                    "is_entry_permission": False,
                    "changes_trading_thresholds": False,
                }
            results["market_indicator_prewarm"] = market_indicator_prewarm
            if run_market_analysis and market_feature_vectors:
                self._set_loop_stage("indicator_hydration")
                (
                    hydrated_market_feature_vectors,
                    hydration_diagnostics,
                ) = await self._hydrate_prewarmed_market_candidates(market_feature_vectors)
                market_feature_vectors = hydrated_market_feature_vectors
                feature_vectors.update(hydrated_market_feature_vectors)
                if market_feature_vectors:
                    market_feature_vectors = self._rank_auto_feature_vectors(
                        market_feature_vectors,
                        len(market_feature_vectors),
                    )
                    hydration_diagnostics["post_prewarm_rank"] = self._safe_dict(
                        getattr(self, "_last_auto_feature_rank_diagnostics", None)
                    )
                    market_feature_vectors_after_rank = dict(market_feature_vectors)
                    rank_diagnostics_snapshot = self._safe_dict(
                        getattr(self, "_last_auto_feature_rank_diagnostics", None)
                    )
                if market_feature_vectors:
                    market_regime_context = self._market_regime_context(market_feature_vectors)
                    self._set_loop_stage("build_strategy_context_after_hydration")
                    strategy_mode_context = await self._strategy_mode_context(
                        self._get_model_execution_mode(ENSEMBLE_TRADER_NAME),
                        market_regime_context,
                        open_positions,
                    )
                    strategy_mode_context["portfolio_correlation"] = (
                        build_portfolio_correlation_context(
                            feature_vectors,
                            open_positions,
                        )
                    )
                    hydration_diagnostics["regime_recomputed_after_prewarm"] = True
            else:
                hydration_diagnostics = {
                    "status": "skipped",
                    "requested_count": 0,
                    "hydrated_count": 0,
                    "unavailable_symbols": [],
                    "is_entry_permission": False,
                    "changes_trading_thresholds": False,
                }
            results["market_prewarmed_feature_hydration"] = hydration_diagnostics
            hydration_pending_symbols = self._market_hydration_pending_symbols(
                hydration_diagnostics
            )
            if hydration_pending_symbols:
                # Remove a stale normal defer entry from an earlier round. The
                # background prewarm worker owns retries for these symbols.
                for symbol in hydration_pending_symbols:
                    self._market_defer_tracker().complete(symbol)
                hydration_diagnostics["pending_count"] = len(hydration_pending_symbols)
                hydration_diagnostics["pending_symbols"] = hydration_pending_symbols
                hydration_diagnostics["pending_diagnostic_boundary"] = (
                    "Background indicator preparation is pending; this is not an "
                    "analysis timeout, failure, overdue candidate, or entry veto."
                )
            hydration_unavailable_symbols = self._market_hydration_unavailable_symbols(
                hydration_diagnostics
            )
            if hydration_unavailable_symbols:
                self._market_defer_tracker().defer_many(
                    hydration_unavailable_symbols,
                    "indicator_hydration_unavailable",
                )
                unresolved_market_keys.update(
                    self._normalize_position_symbol(symbol)
                    for symbol in hydration_unavailable_symbols
                    if self._normalize_position_symbol(symbol)
                )
            unresolved_market_keys.update(
                self._normalize_position_symbol(symbol)
                for symbol in hydration_pending_symbols
                if self._normalize_position_symbol(symbol)
            )
            self._complete_resolved_market_candidates(
                market_feature_vectors_before_rank,
                market_feature_vectors,
                unresolved_market_keys,
            )
            if run_market_analysis and market_feature_vectors:
                market_feature_vectors, timeout_cooldown_diagnostics = (
                    self._filter_market_symbol_timeout_cooldowns(market_feature_vectors)
                )
                self._market_defer_tracker().defer_many(
                    timeout_cooldown_diagnostics.get("skipped_symbols") or [],
                    "timeout_cooldown",
                )
                results["market_symbol_timeout_cooldowns"] = timeout_cooldown_diagnostics
            else:
                results["market_symbol_timeout_cooldowns"] = {
                    "read_only": True,
                    "is_entry_gate": False,
                    "cooldown_seconds": MARKET_SYMBOL_TIMEOUT_RETRY_COOLDOWN_SECONDS,
                    "skipped_count": 0,
                    "skipped_symbols": [],
                    "active_cooldown_count": len(
                        getattr(self, "_market_timeout_retry_not_before", {}) or {}
                    ),
                }
            if run_market_analysis and market_feature_vectors:
                self._set_loop_stage("candidate_selection")
                await self._ensure_market_analysis_selection_history()
                selectable_market_vectors = dict(market_feature_vectors)
                market_feature_vectors = self._select_market_analysis_candidates(
                    market_feature_vectors,
                    market_symbol_budget,
                    analysis_budget_context=analysis_budget_context,
                )
                selection_diagnostics = self._safe_dict(
                    analysis_budget_context.get("market_analysis_selection")
                )
                selected_market_keys = {
                    self._normalize_position_symbol(symbol)
                    for symbol in market_feature_vectors
                    if self._normalize_position_symbol(symbol)
                }
                cooldown_excluded_keys = {
                    self._normalize_position_symbol(symbol)
                    for symbol in selection_diagnostics.get("cooldown_excluded_symbols") or []
                    if self._normalize_position_symbol(symbol)
                }
                if selection_diagnostics.get("cooldown_history_ready", True) is not False:
                    defer_diagnostics = self._defer_unselected_market_candidates(
                        selectable_market_vectors,
                        selected_keys=selected_market_keys,
                        cooldown_excluded_keys=cooldown_excluded_keys,
                    )
                    selection_diagnostics["indicator_hydration_deferred_symbols"] = (
                        defer_diagnostics["indicator_hydration_unavailable"]
                    )[:50]
                    selection_diagnostics["indicator_hydration_deferred_count"] = len(
                        defer_diagnostics["indicator_hydration_unavailable"]
                    )
                    selection_diagnostics["shortlist_capacity_deferred_symbols"] = (
                        defer_diagnostics["shortlist_capacity"]
                    )[:50]
                    selection_diagnostics["shortlist_capacity_deferred_count"] = len(
                        defer_diagnostics["shortlist_capacity"]
                    )
                # A normal cooldown is not a failed/deferred task.  Keeping
                # it in the retry queue would make the next feature-fetch
                # budget prioritize the same recently analyzed symbols and
                # starve the rotating market universe.  The selection
                # diagnostics already retain the excluded symbols and age.
                self._market_defer_tracker().begin_many(market_feature_vectors)
                market_feature_vectors = self._rotate_market_feature_vectors_for_deferred_coverage(
                    market_feature_vectors,
                    analysis_budget_context=analysis_budget_context,
                )
            market_feature_vectors_after_dedupe = dict(market_feature_vectors)
            market_candidate_funnel = self._market_candidate_funnel_snapshot(
                scan_symbols=list(scan_symbols or []),
                open_position_filter=open_position_filter,
                unclaimed_filter=unclaimed_filter_for_funnel,
                fetch_symbols=list(fetch_symbols or []),
                feature_fetch_budget_diagnostics=feature_fetch_budget_diagnostics,
                feature_vectors=feature_vectors,
                invalid_symbols=invalid_symbols,
                market_feature_vectors_before_rank=market_feature_vectors_before_rank,
                market_feature_vectors_after_rank=market_feature_vectors_after_rank,
                market_feature_vectors_after_dedupe=market_feature_vectors_after_dedupe,
                rank_diagnostics=rank_diagnostics_snapshot,
                analysis_budget_context=analysis_budget_context,
                market_symbol_budget=market_symbol_budget,
                run_market_analysis=run_market_analysis,
                analysis_scope=analysis_scope,
            )
            results["market_candidate_funnel"] = market_candidate_funnel
            results["analysis_budget"] = analysis_budget_context
            logger.info(
                "analysis budget selected",
                risk_level=analysis_budget_context.get("risk_level"),
                position_max_groups=analysis_budget_context.get("position_max_groups"),
                market_symbol_limit=analysis_budget_context.get("market_symbol_limit"),
                forced_exit_groups=analysis_budget_context.get("forced_exit_groups"),
                priority_groups=analysis_budget_context.get("priority_groups"),
                target_position_groups=analysis_budget_context.get("target_position_groups"),
                budget_source=analysis_budget_context.get("budget_source"),
                reason=analysis_budget_context.get("reason"),
                analysis_scope=analysis_scope,
            )
            strategy_mode_context["analysis_budget"] = analysis_budget_context
            logger.info(
                "market regime prediction",
                mode=market_regime_context.get("mode"),
                sample_count=market_regime_context.get("sample_count"),
                reason=market_regime_context.get("reason"),
            )
            logger.info(
                "strategy mode selected",
                strategy=strategy_mode_context.get("strategy"),
                posture=strategy_mode_context.get("posture"),
                exposure=strategy_mode_context.get("position_exposure"),
                reason=strategy_mode_context.get("reason"),
            )

            self._set_loop_stage("refresh_position_prices")
            if self._should_refresh_position_prices_before_review(analysis_scope):
                refresh_diagnostics = await self.okx_sync_service.refresh_position_prices(
                    feature_vectors
                )
                self._last_position_price_refresh_diagnostics = self._safe_dict(refresh_diagnostics)
                results["position_price_refresh"] = {
                    "read_only": True,
                    "is_entry_gate": False,
                    "skipped": False,
                    "reason": "position/full round refreshes persisted open-position prices before review",
                    "diagnostics": self._safe_dict(refresh_diagnostics),
                }
            else:
                results["position_price_refresh"] = {
                    "read_only": True,
                    "is_entry_gate": False,
                    "skipped": True,
                    "reason": (
                        "market-only round skips synchronous open-position price refresh; "
                        "position review and background OKX sync own persisted position pricing"
                    ),
                }

            # 2.5 Enforce stop-loss / take-profit before AI decisions
            review_blocked_keys: set[tuple[str, str]] = set()
            if run_position_analysis:
                self._set_loop_stage("position_review")
                (
                    open_positions,
                    review_blocked_keys,
                ) = await self.position_review_service.review_open_positions(
                    feature_vectors=feature_vectors,
                    results=results,
                    round_decision_ids=round_decision_ids,
                    open_positions=open_positions,
                    position_entry_pause_reason=entry_pause_reason,
                    max_groups_override=int(
                        analysis_budget_context.get("position_max_groups")
                        or POSITION_REVIEW_MAX_GROUPS_PER_ROUND
                    ),
                    claimed_analysis_symbols=claimed_analysis_symbols,
                    round_deadline_monotonic=round_deadline_monotonic,
                )
                strategy_mode_context = self._refresh_dynamic_capacity(
                    open_positions=open_positions,
                    strategy_context=strategy_mode_context,
                    market_regime=market_regime_context,
                    account_equity=float(strategy_mode_context.get("account_equity") or 0.0),
                )

            # 3. Collect all entry decisions from all symbols/models
            all_candidates: list[tuple[str, str, DecisionOutput, Any, int | None]] = []
            staged_entry_counts = self.entry_capacity.empty_staged_counts()
            market_round_skipped_by_budget: list[str] = []
            market_round_defer_reason: str | None = None
            market_timeout_retry_symbols: list[str] = []

            if new_pair_market_pause_applied:
                self.market_decision_result_recorder.append_result(
                    results=results,
                    model_name=ENSEMBLE_TRADER_NAME,
                    symbol="ALL",
                    decision_or_action="hold",
                    model_mode=self._get_model_execution_mode(ENSEMBLE_TRADER_NAME),
                    approved=False,
                    execution_status="paused",
                    reason=entry_pause_reason,
                )

            market_feature_items = list(market_feature_vectors.items())
            market_execution_cost_facts: dict[str, dict[str, Any]] = {}
            # The scheduler budget covers the complete market round. Starting
            # this clock after feature discovery made the apparent AI budget
            # healthy while the real round already consumed most of its time.
            market_ai_started_at = round_start
            market_ai_budget_seconds = self.market_round_time_budget_seconds(
                strategy_context=strategy_mode_context,
                market_symbol_count=len(market_feature_items),
            )
            elapsed_before_market_ai = self._round_elapsed_seconds(market_ai_started_at)
            market_ai_deadline_monotonic = asyncio.get_running_loop().time() + max(
                market_ai_budget_seconds - elapsed_before_market_ai, 0.0
            )
            for market_index, (symbol, fv) in enumerate(market_feature_items):
                budget_defer_reason = self._market_ai_budget_defer_reason(
                    market_ai_started_at,
                    strategy_context=strategy_mode_context,
                    market_symbol_count=len(market_feature_items),
                )
                if budget_defer_reason is not None:
                    remaining = [
                        item_symbol for item_symbol, _item_fv in market_feature_items[market_index:]
                    ]
                    market_round_skipped_by_budget = remaining
                    market_round_defer_reason = budget_defer_reason
                    budget_seconds = self.market_round_time_budget_seconds(
                        strategy_context=strategy_mode_context,
                        market_symbol_count=len(market_feature_items),
                    )
                    start_reserve_seconds = self.market_symbol_start_reserve_seconds(
                        strategy_context=strategy_mode_context,
                        market_symbol_count=len(market_feature_items),
                    )
                    market_ai_elapsed_seconds = self._round_elapsed_seconds(market_ai_started_at)
                    full_round_elapsed_seconds = self._round_elapsed_seconds(round_start)
                    remaining_budget_seconds = max(
                        budget_seconds - market_ai_elapsed_seconds,
                        0.0,
                    )
                    warning = (
                        "本轮市场 AI 分析已达到调度时间预算，剩余候选顺延到后续轮次；"
                        "这不是开仓门槛，只用于防止单轮分析拖住系统心跳。"
                    )
                    budget_diagnostic = {
                        "defer_reason": budget_defer_reason,
                        "elapsed_seconds": round(market_ai_elapsed_seconds, 3),
                        "market_ai_elapsed_seconds": round(market_ai_elapsed_seconds, 3),
                        "full_round_elapsed_seconds": round(full_round_elapsed_seconds, 3),
                        "budget_seconds": round(budget_seconds, 3),
                        "remaining_budget_seconds": round(remaining_budget_seconds, 3),
                        "start_reserve_seconds": round(start_reserve_seconds, 3),
                        "skipped_count": len(remaining),
                        "skipped_symbols": remaining[:10],
                    }
                    if budget_defer_reason == "time_budget_exhausted":
                        logger.warning(
                            "market analysis round reached time budget",
                            **budget_diagnostic,
                        )
                        results.setdefault("warnings", []).append(
                            {
                                "model": ENSEMBLE_TRADER_NAME,
                                "symbol": "ALL",
                                "warning": warning,
                                "elapsed_seconds": round(market_ai_elapsed_seconds, 3),
                                "market_ai_elapsed_seconds": round(
                                    market_ai_elapsed_seconds,
                                    3,
                                ),
                                "full_round_elapsed_seconds": round(
                                    full_round_elapsed_seconds,
                                    3,
                                ),
                                "budget_seconds": round(budget_seconds, 3),
                                "remaining_budget_seconds": round(
                                    remaining_budget_seconds,
                                    3,
                                ),
                                "market_symbol_start_reserve_seconds": round(
                                    start_reserve_seconds,
                                    3,
                                ),
                                "skipped_symbols": remaining[:20],
                            }
                        )
                    else:
                        logger.info(
                            "market analysis deferred by next-symbol start reserve",
                            **budget_diagnostic,
                        )
                        results.setdefault("market_analysis_scheduler_deferrals", []).append(
                            {
                                "read_only": True,
                                "is_entry_gate": False,
                                "reason": budget_defer_reason,
                                "remaining_budget_seconds": round(
                                    remaining_budget_seconds,
                                    3,
                                ),
                                "required_start_reserve_seconds": round(
                                    start_reserve_seconds,
                                    3,
                                ),
                                "deferred_symbols": remaining[:20],
                            }
                        )
                    self._market_defer_tracker().defer_many(
                        remaining,
                        (
                            "round_time_budget"
                            if budget_defer_reason == "time_budget_exhausted"
                            else "next_symbol_start_reserve"
                        ),
                    )
                    break
                if not await self._try_claim_analysis_symbol(symbol, "market"):
                    self._market_defer_tracker().defer(
                        symbol,
                        "analysis_claim_conflict",
                    )
                    logger.info(
                        "market symbol skipped because another analysis owns it", symbol=symbol
                    )
                    continue
                claimed_analysis_symbols.append(symbol)
                claimed_symbol_keys.add(self._normalize_position_symbol(symbol))
                self._set_loop_stage(f"market_ai:{symbol}")

                results["symbols_processed"] += 1
                fv = await self._fresh_feature_vector_for_analysis(symbol, fv)
                if not self._is_valid_feature_vector(fv):
                    self._market_defer_tracker().defer(
                        symbol,
                        "fresh_feature_unavailable",
                    )
                    logger.warning("skip symbol after fresh feature check failed", symbol=symbol)
                    continue
                model_name = ENSEMBLE_TRADER_NAME
                model_mode = self._get_model_execution_mode(model_name)
                if model_mode not in market_execution_cost_facts:
                    market_execution_cost_facts[
                        model_mode
                    ] = await self._market_execution_cost_facts(model_mode)
                attach_execution_cost_facts(
                    fv,
                    market_execution_cost_facts.get(model_mode),
                )
                seal_feature_availability(fv)
                feature_vectors[symbol] = fv
                symbol_started_monotonic = asyncio.get_running_loop().time()
                context_timeout_seconds = self.market_symbol_context_timeout_seconds()
                context_deadline_monotonic = min(
                    symbol_started_monotonic + max(context_timeout_seconds, 0.05),
                    max(
                        market_ai_deadline_monotonic - MARKET_MODEL_COMPLETION_RESERVE_SECONDS,
                        symbol_started_monotonic,
                    ),
                )
                market_analysis_progress = self._market_analysis_progress_snapshot(
                    symbol=symbol,
                    market_index=market_index,
                    market_total=len(market_feature_items),
                    round_start=round_start,
                    market_ai_started_at=market_ai_started_at,
                    strategy_context=strategy_mode_context,
                )
                market_analysis_progress["context_preparation_timeout_seconds"] = round(
                    context_timeout_seconds, 3
                )
                market_analysis_progress["symbol_timeout_isolated"] = True
                market_context_timings: list[dict[str, Any]] = []
                (
                    memory_context,
                    ml_signal_context,
                    local_ai_tools_context,
                ) = await self._market_independent_quant_contexts(
                    symbol=symbol,
                    fv=fv,
                    open_positions=open_positions,
                    context_deadline_monotonic=context_deadline_monotonic,
                    market_ai_deadline_monotonic=market_ai_deadline_monotonic,
                    timings=market_context_timings,
                )
                direction_competition_context = self._direction_competition_context(
                    fv,
                    ml_signal_context,
                    local_ai_tools_context,
                    market_regime_context,
                    strategy_mode_context,
                )
                entry_candidate_evidence = self._ai_entry_candidate_evidence(
                    fv,
                    strategy_mode_context,
                    ml_signal_context,
                    local_ai_tools_context,
                    direction_competition_context,
                    memory_context.get("memory_feedback"),
                )
                market_agent_skills = self.agent_skills.market_skills(
                    new_pair_pause_reason=market_analysis_pause_reason,
                    ml_signal=ml_signal_context,
                    local_ai_tools=local_ai_tools_context,
                    market_regime=market_regime_context,
                    strategy_mode=strategy_mode_context,
                )
                prefilter_reason = self.entry_market_llm_prefilter.skip_reason(
                    fv,
                    local_ai_tools_context,
                    open_positions=open_positions,
                )
                market_data_quality_issue = (
                    self.entry_market_data_quality.observation_issue(
                        fv, stage_label="AI observation"
                    )
                    if prefilter_reason
                    else None
                )
                if prefilter_reason:
                    market_analysis_progress["context_preparation_duration_seconds"] = round(
                        max(
                            asyncio.get_running_loop().time() - symbol_started_monotonic,
                            0.0,
                        ),
                        3,
                    )
                    quick_raw = {
                        "analysis_type": "market",
                        "fast_prefilter": {
                            "skipped_llm": True,
                            "reason": prefilter_reason,
                            "market_data_quality": (
                                market_data_quality_issue.as_dict()
                                if market_data_quality_issue
                                else None
                            ),
                            "feature_opportunity_score": round(
                                self._feature_opportunity_score(fv), 4
                            ),
                        },
                        "ml_signal": ml_signal_context,
                        "local_ai_tools": local_ai_tools_context,
                        "direction_competition": direction_competition_context,
                        "entry_candidate_evidence": entry_candidate_evidence,
                        "market_context_timings": market_context_timings,
                        "market_candidate_funnel": market_candidate_funnel,
                        "agent_skills": {
                            "version": 1,
                            "phases": {
                                "market_prefilter": {
                                    "phase": "market_prefilter",
                                    "recorded_at": datetime.now(UTC).isoformat(),
                                    "note": prefilter_reason,
                                    "skills": [skill.to_dict() for skill in market_agent_skills],
                                },
                            },
                            "summary": self.agent_skills.summary(market_agent_skills),
                        },
                    }
                    quick_decision = DecisionOutput(
                        model_name=ENSEMBLE_TRADER_NAME,
                        symbol=symbol,
                        action=Action.HOLD,
                        confidence=0.0,
                        reasoning=prefilter_reason,
                        position_size_pct=0.0,
                        suggested_leverage=1.0,
                        stop_loss_pct=0.0,
                        take_profit_pct=0.0,
                        raw_response=quick_raw,
                        feature_snapshot=fv.to_dict() if hasattr(fv, "to_dict") else {},
                    )
                    self._attach_market_candidate_funnel(
                        quick_decision,
                        market_candidate_funnel,
                        market_analysis_progress,
                    )
                    self._attach_strategy_learning_context(quick_decision, strategy_mode_context)
                    decision_db_id = await self._log_decision(
                        quick_decision, is_paper=(model_mode == "paper")
                    )
                    if decision_db_id is not None:
                        round_decision_ids.add(decision_db_id)
                        round_decisions[decision_db_id] = quick_decision
                        await self._mark_decision_reason(decision_db_id, prefilter_reason)
                        self._remember_market_analysis_observation(symbol, fv)
                        self._market_defer_tracker().complete(symbol)
                    else:
                        self._market_defer_tracker().defer(
                            symbol,
                            "decision_persistence_failed",
                        )
                    self._decision_count += 1
                    # Fast prefilter decisions are still valid market
                    # observations. Persist their delayed outcomes so model
                    # training can advance even when most candidates are
                    # filtered before expensive expert calls and no entries
                    # are opened.
                    await self._persist_market_shadow_sample(
                        decision_id=decision_db_id,
                        decision=quick_decision,
                        feature_vector=fv,
                        model_mode=model_mode,
                        local_ai_tools_context=local_ai_tools_context,
                        ml_signal_context=ml_signal_context,
                    )
                    self.market_decision_result_recorder.append_result(
                        results=results,
                        model_name=model_name,
                        symbol=symbol,
                        decision_or_action="hold",
                        model_mode=model_mode,
                        approved=True,
                        execution_status="fast_prefilter",
                        reason=prefilter_reason,
                        confidence=0.0,
                    )
                    continue
                analysis_started = datetime.now(UTC)
                model_started_monotonic = asyncio.get_running_loop().time()
                symbol_timeout_seconds = self.market_symbol_analysis_timeout_seconds(
                    remaining_round_seconds=max(
                        market_ai_deadline_monotonic - model_started_monotonic,
                        0.0,
                    ),
                    remaining_symbol_count=len(market_feature_items) - market_index,
                )
                model_start_defer_reason = self.market_symbol_model_start_defer_reason(
                    symbol_timeout_seconds
                )
                if model_start_defer_reason is not None:
                    remaining = [
                        item_symbol for item_symbol, _item_fv in market_feature_items[market_index:]
                    ]
                    market_round_skipped_by_budget = remaining
                    market_round_defer_reason = model_start_defer_reason
                    self._market_defer_tracker().defer_many(
                        remaining,
                        "round_time_budget",
                    )
                    logger.info(
                        "market model stage deferred before expert coordination",
                        symbol=symbol,
                        skipped_count=len(remaining),
                        defer_reason=model_start_defer_reason,
                        available_model_seconds=round(symbol_timeout_seconds, 3),
                        required_model_seconds=MARKET_SYMBOL_ANALYSIS_MIN_SECONDS,
                    )
                    results.setdefault("market_analysis_scheduler_deferrals", []).append(
                        {
                            "read_only": True,
                            "is_entry_gate": False,
                            "reason": model_start_defer_reason,
                            "symbol": symbol,
                            "available_model_seconds": round(symbol_timeout_seconds, 3),
                            "required_model_seconds": MARKET_SYMBOL_ANALYSIS_MIN_SECONDS,
                            "context_preparation_duration_seconds": round(
                                max(model_started_monotonic - symbol_started_monotonic, 0.0),
                                3,
                            ),
                            "deferred_symbols": remaining[:20],
                        }
                    )
                    break
                symbol_deadline_monotonic = model_started_monotonic + max(
                    symbol_timeout_seconds, 0.05
                )
                market_analysis_progress["context_preparation_duration_seconds"] = round(
                    max(model_started_monotonic - symbol_started_monotonic, 0.0),
                    3,
                )
                market_analysis_progress["model_inference_timeout_seconds"] = round(
                    symbol_timeout_seconds, 3
                )
                market_analysis_progress["symbol_analysis_timeout_seconds"] = round(
                    context_timeout_seconds + symbol_timeout_seconds,
                    3,
                )
                ensemble_result = await self._bounded_market_context_value(
                    "ensemble_decision",
                    self.ensemble.decide(
                        fv,
                        {
                            "open_positions": open_positions,
                            "trading_mode": mode_manager.mode.value,
                            "execution_mode": model_mode,
                            **memory_context,
                            "market_regime": market_regime_context,
                            "strategy_mode": strategy_mode_context,
                            "direction_competition": direction_competition_context,
                            "entry_candidate_evidence": entry_candidate_evidence,
                            "ml_signal": (
                                {} if PRE_AGENT_SKILLS_ROLLBACK_MODE else ml_signal_context
                            ),
                            "local_ai_tools": (
                                {} if PRE_AGENT_SKILLS_ROLLBACK_MODE else local_ai_tools_context
                            ),
                            "ml_signal_prompt_enabled": LOCAL_QUANT_PROMPT_ENABLED,
                            "local_ai_tools_prompt_enabled": LOCAL_QUANT_PROMPT_ENABLED,
                            # Each symbol gets an isolated model deadline inside the shared
                            # round budget so one slow provider cannot consume later slots.
                            "_analysis_deadline_monotonic": symbol_deadline_monotonic,
                            "_analysis_budget_scope": "market_symbol_ai",
                            "_analysis_budget_seconds": symbol_timeout_seconds,
                        },
                    ),
                    None,
                    deadline_monotonic=symbol_deadline_monotonic,
                    timeout_seconds=max(
                        symbol_deadline_monotonic - asyncio.get_running_loop().time(),
                        0.0,
                    ),
                    timings=market_context_timings,
                )
                if not isinstance(ensemble_result, tuple) or len(ensemble_result) != 2:
                    market_timeout_retry_symbols.append(symbol)
                    self._market_defer_tracker().defer(symbol, "model_timeout")
                    self._mark_market_symbol_timeout_cooldown(symbol)
                    logger.warning(
                        "market ensemble decision exceeded isolated symbol deadline",
                        symbol=symbol,
                        timeout_seconds=round(symbol_timeout_seconds, 3),
                    )
                    results.setdefault("warnings", []).append(
                        {
                            "model": ENSEMBLE_TRADER_NAME,
                            "symbol": symbol,
                            "warning": (
                                "当前候选的模型分析超过独立时间上限，本次按观望记录并继续分析后续候选；"
                                "本次不会开仓，也不会改变风控条件。"
                            ),
                            "diagnostic_code": "market_symbol_model_timeout",
                            "timeout_seconds": round(symbol_timeout_seconds, 3),
                            "market_context_timings": market_context_timings,
                        }
                    )
                    decision = self._market_analysis_timeout_hold(
                        fv,
                        timeout_seconds=symbol_timeout_seconds,
                        market_context_timings=market_context_timings,
                        attempted_experts=list(MARKET_ANALYSIS_EXPERT_NAMES),
                    )
                    _opinions = {}
                else:
                    decision, _opinions = ensemble_result
                market_analysis_progress["model_inference_duration_seconds"] = round(
                    max(asyncio.get_running_loop().time() - model_started_monotonic, 0.0),
                    3,
                )
                if isinstance(decision.raw_response, dict):
                    decision.raw_response.setdefault(
                        "entry_candidate_evidence", entry_candidate_evidence
                    )
                    decision.raw_response["market_context_timings"] = market_context_timings
                await self._apply_live_rules_canary_market_signal(
                    decision,
                    model_name,
                    model_mode,
                    open_positions,
                )
                self._attach_market_candidate_funnel(
                    decision,
                    market_candidate_funnel,
                    market_analysis_progress,
                )
                if decision.is_entry:
                    self._candidate_opportunity_score(decision, strategy_mode_context)
                self._attach_strategy_learning_context(decision, strategy_mode_context)
                self._attach_decision_timing(decision, analysis_started, "market")
                self.agent_skills.attach(
                    decision,
                    phase="market_analysis",
                    skills=market_agent_skills,
                    note="市场分析前的 Agent/Skills 证据快照。",
                )
                decision_db_id = await self._log_decision(
                    decision, is_paper=(model_mode == "paper")
                )
                if decision_db_id is not None:
                    round_decision_ids.add(decision_db_id)
                    round_decisions[decision_db_id] = decision
                    if not self._is_market_analysis_timeout_hold(decision):
                        self._remember_market_analysis_observation(symbol, fv)
                        self._market_defer_tracker().complete(symbol)
                else:
                    self._market_defer_tracker().defer(
                        symbol,
                        "decision_persistence_failed",
                    )
                self._decision_count += 1
                await self._persist_market_shadow_sample(
                    decision_id=decision_db_id,
                    decision=decision,
                    feature_vector=fv,
                    model_mode=model_mode,
                    local_ai_tools_context=local_ai_tools_context,
                    ml_signal_context=ml_signal_context,
                )

                if decision.is_hold:
                    timeout_hold = self._is_market_analysis_timeout_hold(decision)
                    self.market_decision_result_recorder.append_result(
                        results=results,
                        model_name=model_name,
                        symbol=symbol,
                        decision_or_action=decision,
                        model_mode=model_mode,
                        approved=True,
                        execution_status=("model_timeout_hold" if timeout_hold else "hold"),
                        reason=decision.reasoning,
                    )
                    continue

                decision_key = (model_name, self._normalize_position_symbol(symbol))
                if decision_key in review_blocked_keys and not decision.is_hold:
                    reason = "本轮持仓复盘已优先处理该币种，跳过后续重复信号。"
                    if decision_db_id is not None:
                        await self._mark_decision_reason(decision_db_id, reason)
                    self.market_decision_result_recorder.append_result(
                        results=results,
                        model_name=model_name,
                        symbol=symbol,
                        decision_or_action=decision,
                        model_mode=model_mode,
                        approved=True,
                        execution_status="skipped",
                        reason=reason,
                    )
                    continue

                scheduled = self._schedule_market_entry_pipeline(
                    symbol=symbol,
                    model_name=model_name,
                    decision=decision,
                    decision_db_id=decision_db_id,
                    model_mode=model_mode,
                    open_positions=open_positions,
                    feature_vector=fv,
                    staged_entry_counts=staged_entry_counts,
                    strategy_mode_context=strategy_mode_context,
                    market_regime_context=market_regime_context,
                    new_pair_pause_reason=entry_pause_reason,
                )
                if not scheduled:
                    reason = "该币种已有开仓执行任务，当前裁决不重复进入执行队列。"
                    if decision_db_id is not None:
                        await self._mark_decision_reason(decision_db_id, reason)
                    self.market_decision_result_recorder.append_result(
                        results=results,
                        model_name=model_name,
                        symbol=symbol,
                        decision_or_action=decision,
                        model_mode=model_mode,
                        approved=True,
                        execution_status="skipped",
                        reason=reason,
                    )
                    continue
                normalized_symbol = self._normalize_position_symbol(symbol)
                claimed_analysis_symbols[:] = [
                    claimed_symbol
                    for claimed_symbol in claimed_analysis_symbols
                    if self._normalize_position_symbol(claimed_symbol) != normalized_symbol
                ]
                if decision_db_id is not None:
                    round_decision_ids.discard(decision_db_id)
                    round_decisions.pop(decision_db_id, None)
                results.setdefault("market_entry_handoffs", []).append(
                    {
                        "symbol": symbol,
                        "model": model_name,
                        "decision_id": decision_db_id,
                        "status": "queued",
                        "analysis_continues": True,
                    }
                )
                continue

            if market_round_skipped_by_budget:
                market_ai_elapsed_seconds = self._round_elapsed_seconds(market_ai_started_at)
                full_round_elapsed_seconds = self._round_elapsed_seconds(round_start)
                applied_market_budget_seconds = self.market_round_time_budget_seconds(
                    strategy_context=strategy_mode_context,
                    market_symbol_count=len(market_feature_items),
                )
                results["market_analysis_budget"] = {
                    "budget_seconds": round(applied_market_budget_seconds, 3),
                    "elapsed_seconds": round(market_ai_elapsed_seconds, 3),
                    "market_ai_elapsed_seconds": round(market_ai_elapsed_seconds, 3),
                    "full_round_elapsed_seconds": round(full_round_elapsed_seconds, 3),
                    "remaining_budget_seconds": round(
                        max(
                            applied_market_budget_seconds - market_ai_elapsed_seconds,
                            0.0,
                        ),
                        3,
                    ),
                    "market_symbol_start_reserve_seconds": round(
                        self.market_symbol_start_reserve_seconds(
                            strategy_context=strategy_mode_context,
                            market_symbol_count=len(market_feature_items),
                        ),
                        3,
                    ),
                    "budget_clock_scope": "full_market_round",
                    "processed_symbols": int(results.get("symbols_processed") or 0),
                    "deferred_symbols": market_round_skipped_by_budget[:50],
                    "deferred_count": len(market_round_skipped_by_budget),
                    "defer_reason": market_round_defer_reason,
                    "time_budget_exhausted": (market_round_defer_reason == "time_budget_exhausted"),
                    "is_entry_gate": False,
                    "reason": (
                        "市场分析轮次已达到调度时间预算，剩余币种通过滚动扫描顺延；"
                        if market_round_defer_reason == "time_budget_exhausted"
                        else "剩余时间不足以完整启动下一个币种分析，系统主动顺延候选；"
                    ),
                }

            if market_timeout_retry_symbols:
                results["market_symbol_timeouts"] = {
                    "count": len(market_timeout_retry_symbols),
                    "symbols": market_timeout_retry_symbols[:50],
                    "isolated": True,
                    "recorded_as_hold": True,
                    "retry_later": True,
                    "is_entry_gate": False,
                }

            ranked_entry_candidates = self._entry_candidate_queue_policy().ranked(
                all_candidates,
                strategy_mode_context,
            )
            all_candidates = [ranked.candidate for ranked in ranked_entry_candidates]
            for ranked in ranked_entry_candidates:
                _symbol, _model_name, decision, _assessment, decision_db_id = ranked.candidate
                raw_response = self._annotate_candidate_selection(
                    decision,
                    rank=ranked.rank,
                    candidate_count=ranked.candidate_count,
                    selected=False,
                    reason=ranked.wait_reason,
                )
                if decision_db_id is not None:
                    raw_response = await self._record_and_persist_decision_stage(
                        decision_db_id,
                        decision,
                        DecisionStage.STRATEGY_ARBITRATION,
                        DecisionStageStatus.PENDING,
                        ranked.wait_reason,
                        {
                            "rank": ranked.rank,
                            "candidate_count": ranked.candidate_count,
                            "score": round(float(ranked.score), 6),
                            "selected_for_execution": False,
                        },
                    )
                    await self._mark_decision_reason(decision_db_id, ranked.wait_reason)

            filtered_entry_candidates = self._entry_candidate_filter_policy().filter(
                all_candidates,
                strategy_context=strategy_mode_context,
                market_regime_context=market_regime_context,
                open_positions=open_positions,
                staged_entry_counts=staged_entry_counts,
            )
            for rejected in filtered_entry_candidates.rejected_candidates:
                symbol, model_name, decision, _assessment, decision_db_id = rejected.candidate
                if rejected.annotate_raw_response:
                    raw_response = self._annotate_candidate_selection(
                        decision,
                        selected=False,
                        reason=rejected.reason,
                    )
                    if decision_db_id is not None:
                        await self._mark_decision_raw_response(decision_db_id, raw_response)
                if decision_db_id is not None:
                    status = (
                        DecisionStageStatus.BLOCKED
                        if rejected.blocker == "entry_gate"
                        else DecisionStageStatus.SKIPPED
                    )
                    await self._record_and_persist_decision_stage(
                        decision_db_id,
                        decision,
                        DecisionStage.RISK_CHECK,
                        status,
                        rejected.reason,
                        {
                            "blocker": rejected.blocker,
                            "skip_kind": rejected.blocker,
                            "selected_for_execution": False,
                        },
                    )
                    await self._mark_decision_reason(decision_db_id, rejected.reason)
                self.market_decision_result_recorder.append_result(
                    results=results,
                    model_name=model_name,
                    symbol=symbol,
                    decision_or_action=decision,
                    model_mode=self._get_model_execution_mode(model_name),
                    approved=True,
                    execution_status="skipped",
                    reason=rejected.reason,
                )
            all_candidates = filtered_entry_candidates.accepted_candidates

            candidates_to_execute = all_candidates

            # 5. Execute selected entry decisions
            for symbol, model_name, decision, assessment, decision_db_id in candidates_to_execute:
                process_result = await self.market_queued_entry_processor.process(
                    symbol=symbol,
                    model_name=model_name,
                    decision=decision,
                    assessment=assessment,
                    decision_db_id=decision_db_id,
                    results=results,
                    open_positions=open_positions,
                    claimed_symbol_keys=claimed_symbol_keys,
                    staged_entry_counts=staged_entry_counts,
                )
                if process_result.claimed_symbol:
                    claimed_analysis_symbols.append(process_result.claimed_symbol)
                    claimed_symbol_keys.add(
                        self._normalize_position_symbol(process_result.claimed_symbol)
                    )

            # 5. Store recent decisions/executions for dashboard
            self._set_loop_stage("publish_results")
            self._recent_decisions = results.get("decisions", [])[-20:]
            self._recent_executions = results.get("executions", [])[-20:]
            await self._finalize_round_unresolved_decisions(
                round_decision_ids,
                round_decisions,
                "本轮已经结束，但这条候选没有进入下单阶段，也没有拿到最终执行结果。"
                "系统已跳过本次旧信号，下一轮会用最新行情重新排序和评估。",
            )

            # 6. Push updates to dashboard
            await self._publish_dashboard_update(results)
            published_dashboard_update = True

        except asyncio.CancelledError:
            active_stage = self._runtime_state(analysis_scope).current_stage
            elapsed_seconds = round(self._round_elapsed_seconds(round_start), 3)
            cancellation_state = round_cancellation_state.get()
            cancellation_reason = cancellation_state.reason if cancellation_state else None
            stopping = not self._running
            if stopping or cancellation_reason == "shutdown":
                outcome = "shutdown"
                error_text = (
                    f"{analysis_scope} analysis round stopped during {active_stage} "
                    f"after {elapsed_seconds} seconds while the service was stopping."
                )
            elif cancellation_reason == "watchdog":
                outcome = "watchdog_timeout"
                error_text = (
                    f"{analysis_scope} analysis round exceeded its watchdog during {active_stage} "
                    f"after {elapsed_seconds} seconds; remaining work was deferred to the next round."
                )
            else:
                outcome = "external_cancel"
                error_text = (
                    f"{analysis_scope} analysis task cancelled during {active_stage} "
                    f"after {elapsed_seconds} seconds."
                )
            results["cancellation_diagnostic"] = {
                "scope": analysis_scope,
                "active_stage": active_stage,
                "elapsed_seconds": elapsed_seconds,
                "reason": outcome,
                "stage_durations": self._stage_durations_for_scope(analysis_scope),
            }
            self._set_loop_stage(
                "task_cancelled", None if outcome != "external_cancel" else error_text
            )
            # Watchdog and shutdown cancellation are controlled lifecycle
            # outcomes, not infrastructure failures. Keep the scheduler and
            # dashboard from turning these bounded outcomes into a red error.
            results["round_outcome"] = outcome
            results["status"] = "ok" if outcome != "external_cancel" else "error"
            if outcome == "external_cancel":
                results["error"] = error_text
            else:
                results["message"] = error_text
            logger.warning(
                "trading loop iteration cancelled",
                scope=analysis_scope,
                active_stage=active_stage,
                elapsed_seconds=elapsed_seconds,
                reason=outcome,
            )
            await self._finalize_round_unresolved_decisions(
                round_decision_ids,
                round_decisions,
                (
                    "本轮分析/执行任务在服务停止时结束；尚未进入 OKX 提交阶段的旧候选已写入终态。"
                    if outcome == "shutdown"
                    else "本轮分析/执行任务被外层 watchdog 保护性中断；尚未进入 OKX 提交阶段的旧候选已写入终态，"
                    "下一轮会用最新行情重新分析和排序。"
                    if outcome == "watchdog_timeout"
                    else "本轮分析/执行任务被外部取消；尚未进入 OKX 提交阶段的旧候选已写入终态。"
                ),
            )
            raise
        except Exception as e:
            error_text = safe_error_text(e, limit=180)
            self._set_loop_stage("error", error_text)
            await self._finalize_round_unresolved_decisions(
                round_decision_ids,
                round_decisions,
                f"本轮执行异常中断，未能完成最终状态回写：{safe_error_text(e, limit=120)}",
            )
            logger.error("trading loop iteration failed", error=error_text)
            results["status"] = "error"
            results["error"] = error_text

        finally:
            for symbol in claimed_analysis_symbols:
                await self._release_analysis_symbol(symbol)
            claimed_analysis_symbols.clear()
            if analysis_scope == "market":
                deferred_snapshot = self._market_defer_snapshot(
                    monitoring_active=run_market_analysis,
                )
                results["market_analysis_deferred"] = deferred_snapshot
                funnel = results.get("market_candidate_funnel")
                if isinstance(funnel, dict):
                    funnel["market_analysis_deferred"] = deferred_snapshot
            round_duration = (datetime.now(UTC) - round_start).total_seconds()
            results["duration_ms"] = round(round_duration * 1000)
            if analysis_scope == "market":
                funnel = results.get("market_candidate_funnel")
                if isinstance(funnel, dict):
                    self._last_market_candidate_funnel = self._safe_dict(funnel)
                self._last_market_round_summary = {
                    "round_id": round_id,
                    "status": results.get("status"),
                    "symbols_processed": int(results.get("symbols_processed") or 0),
                    "decision_count": len(results.get("decisions") or []),
                    "execution_count": len(results.get("executions") or []),
                    "entry_funnel": build_entry_funnel_report(results.get("decisions") or []),
                    "market_indicator_prewarm": self._safe_dict(
                        results.get("market_indicator_prewarm")
                    ),
                    "market_prewarmed_feature_hydration": self._safe_dict(
                        results.get("market_prewarmed_feature_hydration")
                    ),
                    "market_analysis_deferred": self._safe_dict(
                        results.get("market_analysis_deferred")
                    ),
                    "analysis_budget": {
                        "market_symbol_limit": self._safe_dict(results.get("analysis_budget")).get(
                            "market_symbol_limit"
                        ),
                        "market_limit_policy": self._safe_dict(results.get("analysis_budget")).get(
                            "market_limit_policy"
                        ),
                    },
                }
                if isinstance(funnel, dict):
                    self._last_market_round_summary["market_candidate_funnel"] = self._safe_dict(
                        funnel
                    )
            finished_at = datetime.now(UTC)
            self._finish_runtime_round(
                analysis_scope,
                finished_at,
                ok=results.get("status") == "ok",
            )
            self._write_runtime_heartbeat()
            if not published_dashboard_update:
                try:
                    await self._publish_dashboard_update(results)
                except Exception as exc:
                    logger.debug(
                        "dashboard update publish failed during loop finalization",
                        error=safe_error_text(exc),
                    )
            _analysis_scope_context.reset(scope_token)
            _analysis_round_id_context.reset(round_id_token)
        return results

    def _should_run_full_reconciliation_at_round_start(self, analysis_scope: str) -> bool:
        if analysis_scope == "full":
            return True
        if analysis_scope != "position":
            return False
        # The independent authoritative-sync loop is the normal owner of OKX
        # current-position reconciliation. Repeating the same private API pass
        # at every position round caused overlapping position/protection calls
        # and made both callers time out. A position round only takes over when
        # the background fact is stale, degraded, or requires attention.
        return not self._okx_authoritative_sync_context_is_usable_for_market_scan()

    @staticmethod
    def _should_refresh_position_prices_before_review(analysis_scope: str) -> bool:
        return analysis_scope in {"full", "position"}

    @staticmethod
    def _should_recover_pending_exits_for_scope(analysis_scope: str) -> bool:
        return analysis_scope in {"full", "position"}

    async def start(self) -> None:
        """Start the continuous trading loop."""
        await self.initialize()
        interrupted_commands = await self.trading_control_commands.recover_interrupted_commands()
        if interrupted_commands:
            logger.warning(
                "frozen interrupted trading control commands",
                count=interrupted_commands,
            )
        self._running = True
        self._start_time = datetime.now(UTC)
        self._ensure_market_shadow_sample_worker()
        self.start_model_training()

        logger.info(
            "trading service started",
            mode=mode_manager.mode.value,
            scheduler="parallel_market_position",
            decision_interval_seconds=settings.decision_interval_seconds,
            market_loop_interval_seconds=self.market_loop_interval_seconds(),
            position_loop_interval_seconds=self.position_loop_interval_seconds(),
        )

        self._position_analysis_task = asyncio.create_task(
            self.position_review_service.loop(self.position_loop_interval_seconds)
        )
        self._market_analysis_task = asyncio.create_task(
            self.market_analysis_service.loop(self.market_loop_interval_seconds)
        )
        self._runtime_heartbeat_task = asyncio.create_task(self._runtime_heartbeat_loop())
        self._okx_authoritative_sync_task = asyncio.create_task(self._okx_authoritative_sync_loop())
        self._okx_settlement_fact_sync_task = asyncio.create_task(
            self._okx_settlement_fact_sync_loop()
        )
        self._okx_position_settlement_sync_task = asyncio.create_task(
            self._okx_position_settlement_sync_loop()
        )
        self._okx_lifecycle_fragment_repair_task = asyncio.create_task(
            self._okx_lifecycle_fragment_repair_loop()
        )
        self._trading_control_command_task = asyncio.create_task(
            self._trading_control_command_loop()
        )
        self._shadow_backtest_maintenance_task = asyncio.create_task(
            self._shadow_backtest_maintenance_loop()
        )
        try:
            await asyncio.gather(
                self._position_analysis_task,
                self._market_analysis_task,
                self._runtime_heartbeat_task,
                self._okx_authoritative_sync_task,
                self._okx_settlement_fact_sync_task,
                self._okx_position_settlement_sync_task,
                self._okx_lifecycle_fragment_repair_task,
                self._trading_control_command_task,
                self._shadow_backtest_maintenance_task,
            )
        except asyncio.CancelledError:
            pass

    async def _trading_control_command_loop(self) -> None:
        """Let this execution owner consume Dashboard close commands serially."""
        while self._running:
            try:
                processed = await self.trading_control_commands.process_once(
                    close_all=self.manual_close_all_positions,
                    close_position=self.manual_close_position,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception(
                    "trading control command worker failed",
                    error=safe_error_text(exc),
                )
                processed = False
            await asyncio.sleep(0.25 if processed else 1.0)

    async def stop(self) -> None:
        """Stop the trading loop gracefully."""
        self._running = False
        self._write_runtime_heartbeat()
        await self.stop_model_training()
        await self._stop_strategy_context_background_tasks()
        for task in (
            getattr(self, "_position_analysis_task", None),
            getattr(self, "_market_analysis_task", None),
            getattr(self, "_runtime_heartbeat_task", None),
            getattr(self, "_okx_authoritative_sync_task", None),
            getattr(self, "_okx_order_fact_sync_task", None),
            getattr(self, "_okx_settlement_fact_sync_task", None),
            getattr(self, "_okx_position_settlement_sync_task", None),
            getattr(self, "_okx_lifecycle_fragment_repair_task", None),
            getattr(self, "_shadow_backtest_update_task", None),
            getattr(self, "_shadow_backtest_maintenance_task", None),
            getattr(self, "_market_shadow_sample_worker_task", None),
            getattr(self, "_stale_entry_expire_task", None),
            getattr(self, "_market_indicator_prewarm_task", None),
            getattr(self, "_trading_control_command_task", None),
        ):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._position_analysis_task = None
        self._market_analysis_task = None
        self._runtime_heartbeat_task = None
        self._okx_authoritative_sync_task = None
        self._okx_order_fact_sync_task = None
        self._okx_order_fact_sync_force_pending = False
        self._okx_settlement_fact_sync_task = None
        self._okx_position_settlement_sync_task = None
        self._okx_lifecycle_fragment_repair_task = None
        self._shadow_backtest_update_task = None
        self._shadow_backtest_maintenance_task = None
        self._market_shadow_sample_worker_task = None
        self._stale_entry_expire_task = None
        self._market_indicator_prewarm_task = None
        self._trading_control_command_task = None
        market_entry_tasks = list(self._market_entry_task_store().values())
        for task in market_entry_tasks:
            if not task.done():
                task.cancel()
        if market_entry_tasks:
            await asyncio.gather(*market_entry_tasks, return_exceptions=True)
        self._market_entry_pipeline_tasks = {}
        vector_memory_tasks = list(
            (getattr(self, "_vector_memory_context_tasks", {}) or {}).values()
        )
        self._vector_memory_context_tasks = {}
        expert_memory_tasks = list(
            (getattr(self, "_expert_memory_context_tasks", {}) or {}).values()
        )
        self._expert_memory_context_tasks = {}
        memory_context_tasks = [*vector_memory_tasks, *expert_memory_tasks]
        for task in memory_context_tasks:
            if task and not task.done():
                task.cancel()
        if memory_context_tasks:
            await asyncio.gather(*memory_context_tasks, return_exceptions=True)
        feedback_task = getattr(self, "_authoritative_outcome_feedback_task", None)
        if feedback_task is not None and not feedback_task.done():
            feedback_task.cancel()
            await asyncio.gather(feedback_task, return_exceptions=True)
        self._authoritative_outcome_feedback_task = None
        if self.paper_executor:
            await self.paper_executor.shutdown()
        for okx in (self._okx_paper, self._okx_live):
            if okx:
                try:
                    await okx.shutdown()
                except Exception as exc:
                    logger.debug("OKX executor shutdown failed", error=safe_error_text(exc))
        try:
            await self.local_ai_tools.close()
        except Exception as exc:
            logger.debug("local AI tools client shutdown failed", error=safe_error_text(exc))
        await self.models.shutdown_all()
        logger.info("trading service stopped")

    async def _stop_strategy_context_background_tasks(self) -> None:
        """Cancel optional strategy-context refreshes before their DB loop closes."""

        task_stores = (
            getattr(self, "_strategy_context_performance_refresh_task_store", None),
            getattr(self, "_strategy_learning_context_refresh_tasks", None),
        )
        tasks: list[asyncio.Task] = []
        for store in task_stores:
            if not isinstance(store, dict):
                continue
            tasks.extend(task for task in store.values() if isinstance(task, asyncio.Task))
            store.clear()
        pending = [task for task in tasks if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _parse_datetime(self, value: Any) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed.astimezone(UTC)
        except Exception:
            return None

    async def _recover_pending_exit_decisions(
        self,
        results: dict[str, Any],
        open_positions: list[dict],
        round_decision_ids: set[int],
    ) -> None:
        await self.pending_exit_recovery_processor.recover(
            results=results,
            open_positions=open_positions,
            round_decision_ids=round_decision_ids,
        )

    def _entry_side_value(self, decision: DecisionOutput) -> str:
        if decision.action == Action.LONG:
            return "long"
        if decision.action == Action.SHORT:
            return "short"
        return "hold"

    @staticmethod
    def _is_policy_skipped_execution_result(result: ExecutionResult | None) -> bool:
        return TradingService._policy_execution_terminal_status(result) is not None

    @staticmethod
    def _policy_execution_terminal_status(result: ExecutionResult | None) -> str | None:
        raw_response = result.raw_response if result is not None else None
        if not isinstance(raw_response, dict):
            return None
        stage_status = str(raw_response.get("stage_status") or "").lower()
        if stage_status in {"skipped", "blocked"}:
            return stage_status
        if raw_response.get("execution_skipped"):
            return "skipped"
        if raw_response.get("execution_policy_terminal") or raw_response.get("policy_blocker"):
            return "blocked"
        return None

    async def _execute_candidate(
        self,
        symbol: str,
        model_name: str,
        decision: DecisionOutput,
        assessment,
        decision_db_id: int | None,
        results: dict[str, Any],
        open_positions: list[dict] | None = None,
        refresh_exit_positions: bool = True,
    ) -> ExecutionResult | None:
        model_mode = self._get_model_execution_mode(model_name)
        await self._record_strategy_learning_event(
            mode=model_mode,
            model_name=model_name,
            symbol=symbol,
            decision=decision,
            event_type="execution_attempt",
            event_status="pending",
            reason="decision entered execution pipeline",
            decision_id=decision_db_id,
            attribution={
                "source": "execute_candidate",
                "refresh_exit_positions": refresh_exit_positions,
            },
        )
        result = await self.execution_service.execute_candidate(
            symbol,
            model_name,
            decision,
            assessment,
            decision_db_id,
            results,
            open_positions=open_positions,
            refresh_exit_positions=refresh_exit_positions,
        )
        status = result.status.value if result is not None else "missing_result"
        exchange_confirmed = self._is_exchange_confirmed_execution(result)
        no_exchange_position = self._result_has_no_exchange_position(result)
        policy_terminal_status = self._policy_execution_terminal_status(result)
        event_status = (
            "executed"
            if exchange_confirmed
            else "reconciled"
            if no_exchange_position
            else "rejected"
        )
        severity = "info" if exchange_confirmed or no_exchange_position else "warn"
        if policy_terminal_status:
            event_status = policy_terminal_status
            severity = "info" if policy_terminal_status == "skipped" else "warn"
        elif result is None:
            event_status = "failed"
            severity = "error"
        execution_links = await self._strategy_learning_execution_links(
            mode=model_mode,
            model_name=model_name,
            symbol=symbol,
            decision=decision,
            decision_id=decision_db_id,
            result=result,
        )
        await self._record_strategy_learning_event(
            mode=model_mode,
            model_name=model_name,
            symbol=symbol,
            decision=decision,
            event_type="execution_result",
            event_status=event_status,
            reason=(
                self.execution_reason_from_result(result) if result else "missing execution result"
            ),
            severity=severity,
            decision_id=decision_db_id,
            order_id=self._safe_int(execution_links.get("local_order_id"), 0) or None,
            position_id=self._safe_int(execution_links.get("local_position_id"), 0) or None,
            attribution={
                "source": "execute_candidate",
                "status": status,
                **execution_links,
                "exchange_confirmed": exchange_confirmed,
                "no_exchange_position": no_exchange_position,
                "execution_skipped": policy_terminal_status == "skipped",
                "policy_terminal_status": policy_terminal_status,
                "skip_kind": (
                    result.raw_response.get("skip_kind")
                    if result is not None and isinstance(result.raw_response, dict)
                    else None
                ),
            },
        )
        return result

    async def _execute_candidate_locked(
        self,
        symbol: str,
        model_name: str,
        decision: DecisionOutput,
        assessment,
        decision_db_id: int | None,
        results: dict[str, Any],
        open_positions: list[dict] | None = None,
        refresh_exit_positions: bool = True,
    ) -> ExecutionResult | None:
        model_mode = self._get_model_execution_mode(model_name)
        await self._record_strategy_learning_event(
            mode=model_mode,
            model_name=model_name,
            symbol=symbol,
            decision=decision,
            event_type="execution_attempt",
            event_status="pending",
            reason="decision entered locked execution pipeline",
            decision_id=decision_db_id,
            attribution={"source": "execute_candidate_locked"},
        )
        result = await self.execution_service.execute_candidate_locked(
            symbol,
            model_name,
            decision,
            assessment,
            decision_db_id,
            results,
            open_positions=open_positions,
            refresh_exit_positions=refresh_exit_positions,
        )
        exchange_confirmed = self._is_exchange_confirmed_execution(result)
        no_exchange_position = self._result_has_no_exchange_position(result)
        policy_terminal_status = self._policy_execution_terminal_status(result)
        event_status = (
            "executed"
            if exchange_confirmed
            else "reconciled"
            if no_exchange_position
            else "rejected"
        )
        severity = "info" if exchange_confirmed or no_exchange_position else "warn"
        if policy_terminal_status:
            event_status = policy_terminal_status
            severity = "info" if policy_terminal_status == "skipped" else "warn"
        elif result is None:
            event_status = "failed"
            severity = "error"
        execution_links = await self._strategy_learning_execution_links(
            mode=model_mode,
            model_name=model_name,
            symbol=symbol,
            decision=decision,
            decision_id=decision_db_id,
            result=result,
        )
        await self._record_strategy_learning_event(
            mode=model_mode,
            model_name=model_name,
            symbol=symbol,
            decision=decision,
            event_type="execution_result",
            event_status=event_status,
            reason=(
                self.execution_reason_from_result(result) if result else "missing execution result"
            ),
            severity=severity,
            decision_id=decision_db_id,
            order_id=self._safe_int(execution_links.get("local_order_id"), 0) or None,
            position_id=self._safe_int(execution_links.get("local_position_id"), 0) or None,
            attribution={
                "source": "execute_candidate_locked",
                "status": result.status.value if result is not None else "missing_result",
                **execution_links,
                "exchange_confirmed": exchange_confirmed,
                "no_exchange_position": no_exchange_position,
                "execution_skipped": policy_terminal_status == "skipped",
                "policy_terminal_status": policy_terminal_status,
                "skip_kind": (
                    result.raw_response.get("skip_kind")
                    if result is not None and isinstance(result.raw_response, dict)
                    else None
                ),
            },
        )
        return result

    def _is_no_exchange_position_error(self, message: Any) -> bool:
        return self.execution_result_classifier.is_no_exchange_position_error(message)

    def _result_has_no_exchange_position(self, result: ExecutionResult | None) -> bool:
        return self.execution_result_classifier.result_has_no_exchange_position(result)

    def _apply_execution_to_open_positions(
        self,
        open_positions: list[dict],
        model_name: str,
        decision: DecisionOutput,
        execution_result: ExecutionResult,
    ) -> None:
        self.open_positions_execution_applier.apply(
            open_positions,
            model_name,
            decision,
            execution_result,
        )

    async def manual_trade(self, symbol: str, model_name: str | None = None) -> dict[str, Any]:
        """Execute a one-shot AI analysis and trade for a specific symbol.

        Returns a dict with decision, execution result, and any rejection reason.
        """
        result: dict[str, Any] = {
            "symbol": symbol,
            "model": model_name,
            "decision": None,
            "execution": None,
            "approved": False,
            "rejection_reason": None,
        }

        try:
            fv = await self.data_service.get_feature_vector(symbol)
        except Exception as e:
            result["rejection_reason"] = f"Failed to get feature vector: {e}"
            return result

        seal_feature_availability(fv)
        open_positions = await self.okx_sync_service.get_open_positions_context()

        # Manual trades also use the unified multi-model ensemble.
        memory_context = await self._memory_context_with_vector_feedback(symbol)
        ml_signal_context = await self._local_ml_signal_context(fv)
        local_ai_tools_context = await self._local_ai_tools_context(
            fv,
            ml_signal_context,
            open_positions=open_positions,
            include_exit_advice=False,
        )
        market_regime_context = self._market_regime_context({symbol: fv})
        strategy_mode_context = await self._strategy_mode_context(
            self._get_model_execution_mode(ENSEMBLE_TRADER_NAME),
            market_regime_context,
            open_positions,
        )
        analysis_started = datetime.now(UTC)
        decision, _opinions = await self.ensemble.decide(
            fv,
            {
                "open_positions": open_positions,
                "trading_mode": mode_manager.mode.value,
                "manual_override": True,
                **memory_context,
                "market_regime": market_regime_context,
                "strategy_mode": strategy_mode_context,
                "ml_signal": ml_signal_context,
                "local_ai_tools": local_ai_tools_context,
            },
        )
        self._attach_decision_timing(decision, analysis_started, "manual")
        result["model"] = ENSEMBLE_TRADER_NAME
        result_model = str(result["model"])

        if decision is None:
            result["rejection_reason"] = "No actionable decision produced"
            return result

        result["decision"] = {
            "model_name": decision.model_name,
            "symbol": decision.symbol,
            "action": (
                decision.action.value if hasattr(decision.action, "value") else str(decision.action)
            ),
            "confidence": decision.confidence,
            "reasoning": decision.reasoning,
            "position_size_pct": decision.position_size_pct,
        }

        if decision.is_entry:
            self._candidate_opportunity_score(decision, strategy_mode_context)
            try:
                await self._prepare_entry_for_hard_risk(
                    decision,
                    self._get_model_execution_mode(result_model),
                    open_positions,
                )
                result["decision"].update(
                    {
                        "position_size_pct": decision.position_size_pct,
                        "suggested_leverage": decision.suggested_leverage,
                        "stop_loss_pct": decision.stop_loss_pct,
                        "take_profit_pct": decision.take_profit_pct,
                    }
                )
            except Exception as exc:
                result["rejection_reason"] = (
                    "动态费后收益风险预算生成失败，本次手动 entry 失败关闭："
                    f"{safe_error_text(exc, limit=160)}"
                )
                return result

        # Risk assessment: only this model's positions.
        assessment = await self.manual_trade_risk_assessment.assess(
            decision=decision,
            model_name=result_model,
            open_positions=open_positions,
            feature_vector=fv,
            account_balance_provider=self.get_account_balance,
        )

        if not assessment.approved:
            result["rejection_reason"] = assessment.rejection_reason
            return result

        execution_update = await self._manual_trade_execution_processor().execute(
            symbol=symbol,
            model_name=result_model,
            original_decision=decision,
            assessment=assessment,
            open_positions=open_positions,
        )
        result.update(execution_update)
        return result

    async def manual_close_position(
        self,
        position_id: int,
        *,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Close one open position directly through OKX without AI/risk persistence."""
        async with get_session_ctx() as session:
            position = await session.get(Position, int(position_id))
            if position is None:
                return {
                    "approved": False,
                    "position_id": int(position_id),
                    "rejection_reason": "持仓记录不存在。",
                }
            if not position.is_open:
                return {
                    "approved": False,
                    "position_id": position.id,
                    "symbol": position.symbol,
                    "side": position.side,
                    "rejection_reason": "该持仓已经平仓。",
                }
            payload = self._manual_close_position_payload(position)

        return await self._execute_direct_manual_close_payload(payload, reason=reason)

    async def manual_close_all_positions(
        self,
        *,
        mode: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Close every open position in the selected execution mode."""
        selected_mode = "live" if str(mode or "").lower() == "live" else "paper"
        async with get_session_ctx() as session:
            repo = TradeRepository(session)
            rows = await repo.get_position_records(
                execution_mode=selected_mode,
                limit=5000,
                offset=0,
                is_open=True,
            )
            payloads = [self._manual_close_position_payload(position) for position in rows]

        results = []
        for payload in payloads:
            results.append(await self._execute_direct_manual_close_payload(payload, reason=reason))
        closed = sum(1 for item in results if item.get("approved") and item.get("closed"))
        failed = len(results) - closed
        return {
            "approved": failed == 0,
            "mode": selected_mode,
            "requested": len(results),
            "closed": closed,
            "failed": failed,
            "results": results,
        }

    @staticmethod
    def _manual_close_position_payload(position: Position) -> dict[str, Any]:
        return {
            "id": position.id,
            "model_name": position.model_name,
            "mode": position.execution_mode,
            "symbol": position.symbol,
            "side": position.side,
            "quantity": position.quantity,
            "entry_price": position.entry_price,
            "current_price": position.current_price,
            "leverage": position.leverage,
            "unrealized_pnl": position.unrealized_pnl,
        }

    @staticmethod
    def _manual_close_exchange_order_id(result: ExecutionResult) -> str:
        exchange_order_id = str(result.exchange_order_id or "").strip()
        if exchange_order_id:
            return exchange_order_id
        raw_order_id = str(result.order_id or "").strip()
        if raw_order_id in {
            "",
            "okx_native_full_close",
            "okx_native_full_close_not_confirmed",
            "okx_native_full_close_fill_pending",
        }:
            return ""
        return raw_order_id

    @staticmethod
    def _manual_close_order_side(result: ExecutionResult, action: Action) -> str:
        raw_side = str(result.side or "").lower().strip()
        if raw_side in {"buy", "sell"}:
            return raw_side
        return "sell" if action == Action.CLOSE_LONG else "buy"

    @staticmethod
    def _manual_close_exchange_flat_pending_backfill(result: ExecutionResult) -> bool:
        """Accept only a native full close whose exchange position is already zero."""

        raw = result.raw_response if isinstance(result.raw_response, dict) else {}
        if not (
            raw.get("okx_native_close_position") is True
            and raw.get("requires_okx_fill_backfill") is True
        ):
            return False
        try:
            contracts_after = abs(float(raw.get("position_contracts_after") or 0.0))
            remaining_contracts = abs(float(raw.get("remaining_contracts") or 0.0))
        except (TypeError, ValueError):
            return False
        return contracts_after <= 1e-12 and remaining_contracts <= 1e-12

    def _manual_close_exchange_base_quantity(self, exchange_position: dict[str, Any]) -> float:
        info = self._safe_dict(exchange_position.get("info"))
        quantity = self._safe_float(exchange_position.get("quantity"), 0.0)
        if quantity > 0:
            return abs(quantity)
        contracts = self._safe_float(
            exchange_position.get("contracts")
            or exchange_position.get("size")
            or exchange_position.get("positionAmt")
            or info.get("pos")
            or info.get("qty"),
            0.0,
        )
        contract_size = self._safe_float(
            exchange_position.get("contractSize") or exchange_position.get("contract_size"),
            0.0,
        )
        return abs(contracts * contract_size) if contract_size > 0 else 0.0

    async def _manual_close_fraction_for_position(
        self,
        executor: OKXExecutor,
        position: dict[str, Any],
    ) -> float:
        local_qty = self._safe_float(position.get("quantity"), 0.0)
        if local_qty <= 0:
            return 1.0
        side = str(position.get("side") or "").lower()
        symbol = str(position.get("symbol") or "")
        try:
            exchange_positions = await asyncio.wait_for(
                executor.get_positions_strict(symbol),
                timeout=15.0,
            )
        except Exception as exc:
            logger.warning(
                "manual close could not fetch exchange position size; closing full matching side",
                symbol=symbol,
                side=side,
                error=safe_error_text(exc),
            )
            return 1.0
        exchange_qty = sum(
            self._manual_close_exchange_base_quantity(item)
            for item in exchange_positions or []
            if str(item.get("side") or "").lower() == side
        )
        if exchange_qty <= 0:
            return 1.0
        return min(max(local_qty / exchange_qty, 1e-9), 1.0)

    async def _persist_manual_close_result(
        self,
        position_payload: dict[str, Any],
        result: ExecutionResult,
        action: Action,
        *,
        model_name: str,
        execution_mode: str,
    ) -> dict[str, Any]:
        if result.quantity <= 0 or result.price <= 0:
            return {"closed": False, "realized_pnl": 0.0, "close_quantity": 0.0}

        async with get_session_ctx() as session:
            repo = TradeRepository(session)
            position = await session.get(Position, int(position_payload.get("id") or 0))
            if position is None or not position.is_open:
                return {"closed": False, "realized_pnl": 0.0, "close_quantity": 0.0}

            position_qty = self._safe_float(position.quantity, 0.0)
            close_qty = min(self._safe_float(result.quantity, 0.0), position_qty)
            if close_qty <= 0 or position_qty <= 0:
                return {"closed": False, "realized_pnl": 0.0, "close_quantity": 0.0}

            close_fee = self.entry_fee_provider.proportional_fee(
                result.fee,
                close_qty,
                result.quantity,
            )
            entry_fee = await self.entry_fee_provider.entry_fee_for_position(
                session,
                position,
                close_qty,
            )
            from services.okx_realized_pnl import gross_pnl_with_okx_override

            gross_pnl, gross_pnl_source = gross_pnl_with_okx_override(
                side=str(position.side or "").lower(),
                entry_price=position.entry_price,
                exit_price=result.price,
                close_qty=close_qty,
                okx_payload=getattr(result, "raw_response", None),
                okx_total_qty=result.quantity,
            )
            raw_funding_fee, funding_fee_source = funding_fee_from_payload(
                getattr(result, "raw_response", None)
            )
            funding_fee = proportional_signed_value(
                raw_funding_fee,
                close_qty,
                result.quantity,
            )
            pending_fill_backfill = self._manual_close_exchange_flat_pending_backfill(result)
            settlement = build_position_settlement_snapshot(
                close_fill_pnl=gross_pnl,
                entry_fee=entry_fee,
                close_fee=close_fee,
                funding_fee=funding_fee,
                status=(
                    "pending_okx_fill_backfill"
                    if pending_fill_backfill
                    else SETTLEMENT_STATUS_SETTLING
                ),
                source=(
                    "manual_close_okx_fill_pending_backfill"
                    if pending_fill_backfill
                    else "manual_close_execution"
                ),
                synced_at=result.timestamp,
                raw={
                    "gross_pnl_source": gross_pnl_source,
                    "funding_fee_source": funding_fee_source,
                    "close_exchange_order_id": self._manual_close_exchange_order_id(result),
                    "close_quantity": close_qty,
                    "result_quantity": result.quantity,
                },
            )
            realized_pnl = settlement.realized_pnl
            tolerance = max(position_qty * 1e-9, 1e-8)
            closes_position = position_qty - close_qty <= tolerance

            order = await repo.create_order(
                {
                    "model_name": model_name,
                    "execution_mode": execution_mode,
                    "symbol": result.symbol or position.symbol,
                    "side": self._manual_close_order_side(result, action),
                    "order_type": result.order_type or "market",
                    "quantity": close_qty,
                    "price": result.price,
                    "status": result.status.value,
                    "fee": close_fee,
                    "decision_id": None,
                    "exchange_order_id": self._manual_close_exchange_order_id(result),
                    "filled_at": result.timestamp,
                }
            )

            if closes_position:
                position.is_open = False
                position.current_price = result.price
                position.unrealized_pnl = 0.0
                apply_position_settlement_snapshot(position, settlement)
                position.closed_at = result.timestamp
                try:
                    self.position_profit_peaks.remove(model_name, position.symbol, position.side)
                except Exception as exc:
                    logger.debug(
                        "manual close failed to remove position peak",
                        error=safe_error_text(exc),
                    )
            else:
                position.quantity = position_qty - close_qty
                position.current_price = result.price
                if str(position.side or "").lower() == "short":
                    position.unrealized_pnl = (
                        position.entry_price - result.price
                    ) * position.quantity
                else:
                    position.unrealized_pnl = (
                        result.price - position.entry_price
                    ) * position.quantity
                await repo.open_position(
                    {
                        "model_name": model_name,
                        "execution_mode": execution_mode,
                        "symbol": position.symbol,
                        "side": position.side,
                        "quantity": close_qty,
                        "entry_price": position.entry_price,
                        "current_price": result.price,
                        "leverage": position.leverage,
                        "unrealized_pnl": 0.0,
                        "stop_loss_price": position.stop_loss_price,
                        "take_profit_price": position.take_profit_price,
                        "is_open": False,
                        "closed_at": result.timestamp,
                        "created_at": position.created_at,
                        **settlement_payload_fields(settlement),
                    }
                )
            await session.flush()

        result.pnl = realized_pnl
        try:
            await self.account_accounting_service.persist_account_update(
                model_name,
                model_name,
                result,
            )
        except Exception as exc:
            logger.warning(
                "manual close failed to persist account update",
                error=safe_error_text(exc),
            )
        self._invalidate_okx_balance_snapshot_cache_for_model(model_name)
        try:
            self.increment_trade_count()
        except Exception as exc:
            logger.debug("manual close trade counter update failed", error=safe_error_text(exc))
        return {
            "closed": closes_position,
            "realized_pnl": realized_pnl,
            "close_quantity": close_qty,
            "order_id": int(order.id) if getattr(order, "id", None) is not None else None,
            "position_id": int(position.id) if getattr(position, "id", None) is not None else None,
        }

    async def _execute_direct_manual_close_payload(
        self,
        position: dict[str, Any],
        *,
        reason: str | None = None,
    ) -> dict[str, Any]:
        side = str(position.get("side") or "").lower()
        action = (
            Action.CLOSE_LONG if side == "long" else Action.CLOSE_SHORT if side == "short" else None
        )
        if action is None:
            await self._record_strategy_learning_event(
                mode=str(position.get("mode") or mode_manager.mode.value),
                model_name=str(position.get("model_name") or ENSEMBLE_TRADER_NAME),
                symbol=str(position.get("symbol") or ""),
                action="manual_close",
                event_type="manual_close",
                event_status="rejected",
                reason="invalid position side for manual close",
                severity="warn",
                position_id=self._safe_int(position.get("id"), 0) or None,
                attribution={"source": "manual_close", "manual": True},
                exclude_from_training=True,
            )
            return {
                "approved": False,
                "position_id": position.get("id"),
                "symbol": position.get("symbol"),
                "side": side,
                "rejection_reason": "持仓方向无效，无法手动平仓。",
            }

        symbol = str(position.get("symbol") or "")
        model_name = str(position.get("model_name") or ENSEMBLE_TRADER_NAME)
        execution_mode = "live" if str(position.get("mode") or "").lower() == "live" else "paper"
        current_price = self._safe_float(position.get("current_price"), 0.0) or self._safe_float(
            position.get("entry_price"),
            0.0,
        )
        executor = await self.get_okx_executor_for_mode(execution_mode)
        close_fraction = await self._manual_close_fraction_for_position(executor, position)
        reasoning = str(reason or "用户手动平仓")
        decision = DecisionOutput(
            model_name=model_name,
            symbol=symbol,
            action=action,
            confidence=1.0,
            reasoning=reasoning,
            position_size_pct=close_fraction,
            suggested_leverage=self._safe_float(position.get("leverage"), 1.0),
            stop_loss_pct=0.0,
            take_profit_pct=0.0,
            raw_response={
                "manual_close": True,
                "manual_close_position_id": position.get("id"),
                "manual_close_reason": reasoning,
                "close_fraction": close_fraction,
                "exclude_from_training": True,
                "strategy_learning_context": {
                    "manual_close": True,
                    "exclude_from_training": True,
                    "scheduler_reason": "user manual close bypasses AI risk and training",
                },
            },
            feature_snapshot={
                "current_price": current_price,
                "entry_price": self._safe_float(position.get("entry_price"), 0.0),
                "position_current_price": current_price,
                "quantity": self._safe_float(position.get("quantity"), 0.0),
                "timestamp": datetime.now(UTC).isoformat(),
            },
        )

        try:
            async with self._execution_lock:
                execution_result = await asyncio.wait_for(
                    executor.place_order(decision, account_id=model_name),
                    timeout=90.0,
                )
        except TimeoutError:
            await self._record_strategy_learning_event(
                mode=execution_mode,
                model_name=model_name,
                symbol=symbol,
                decision=decision,
                event_type="manual_close",
                event_status="failed",
                reason="manual close OKX timeout",
                severity="error",
                position_id=self._safe_int(position.get("id"), 0) or None,
                attribution={"source": "manual_close", "manual": True, "error": "timeout"},
                exclude_from_training=True,
            )
            return {
                "approved": False,
                "position_id": position.get("id"),
                "symbol": symbol,
                "side": side,
                "rejection_reason": "OKX 手动平仓接口超时，未确认成交。请刷新持仓后再确认。",
            }
        except Exception as exc:
            await self._record_strategy_learning_event(
                mode=execution_mode,
                model_name=model_name,
                symbol=symbol,
                decision=decision,
                event_type="manual_close",
                event_status="failed",
                reason=f"manual close OKX failed: {safe_error_text(exc)}",
                severity="error",
                position_id=self._safe_int(position.get("id"), 0) or None,
                attribution={
                    "source": "manual_close",
                    "manual": True,
                    "error": safe_error_text(exc),
                },
                exclude_from_training=True,
            )
            return {
                "approved": False,
                "position_id": position.get("id"),
                "symbol": symbol,
                "side": side,
                "rejection_reason": f"OKX 手动平仓失败：{safe_error_text(exc)}",
            }

        execution_completed = self._is_exchange_confirmed_execution(execution_result)
        exchange_flat_pending_backfill = self._manual_close_exchange_flat_pending_backfill(
            execution_result
        )
        if not execution_completed and not exchange_flat_pending_backfill:
            await self._record_strategy_learning_event(
                mode=execution_mode,
                model_name=model_name,
                symbol=symbol,
                decision=decision,
                event_type="manual_close",
                event_status="rejected",
                reason=self.execution_reason_from_result(execution_result),
                severity="warn",
                position_id=self._safe_int(position.get("id"), 0) or None,
                attribution={
                    "source": "manual_close",
                    "manual": True,
                    "order_id": execution_result.order_id,
                    "status": execution_result.status.value,
                },
                exclude_from_training=True,
            )
            return {
                "approved": False,
                "position_id": position.get("id"),
                "symbol": symbol,
                "side": side,
                "rejection_reason": self.execution_reason_from_result(execution_result),
                "execution": {
                    "order_id": execution_result.order_id,
                    "status": execution_result.status.value,
                    "quantity": execution_result.quantity,
                    "price": execution_result.price,
                    "pnl": execution_result.pnl,
                },
            }

        persisted = await self._persist_manual_close_result(
            position,
            execution_result,
            action,
            model_name=model_name,
            execution_mode=execution_mode,
        )
        execution_result.pnl = self._safe_float(persisted.get("realized_pnl"), execution_result.pnl)
        await self._record_strategy_learning_event(
            mode=execution_mode,
            model_name=model_name,
            symbol=symbol,
            decision=decision,
            event_type="manual_close",
            event_status="executed",
            reason=reasoning,
            severity="info",
            order_id=self._safe_int(persisted.get("order_id"), 0) or None,
            position_id=self._safe_int(persisted.get("position_id"), 0)
            or self._safe_int(position.get("id"), 0)
            or None,
            attribution={
                "source": "manual_close",
                "manual": True,
                "closed": bool(persisted.get("closed")),
                "realized_pnl": execution_result.pnl,
                "quantity": persisted.get("close_quantity", execution_result.quantity),
                "price": execution_result.price,
                "local_order_id": persisted.get("order_id"),
                "local_position_id": persisted.get("position_id"),
                "exchange_order_id": self._manual_close_exchange_order_id(execution_result),
            },
            exclude_from_training=True,
        )
        return {
            "approved": True,
            "closed": bool(persisted.get("closed")),
            "settlement_pending": exchange_flat_pending_backfill,
            "settlement_status": (
                "pending_okx_fill_backfill" if exchange_flat_pending_backfill else "settled"
            ),
            "position_id": position.get("id"),
            "symbol": symbol,
            "side": side,
            "manual_close": True,
            "exclude_from_training": True,
            "execution": {
                "order_id": execution_result.order_id,
                "exchange_order_id": self._manual_close_exchange_order_id(execution_result),
                "status": execution_result.status.value,
                "quantity": persisted.get("close_quantity", execution_result.quantity),
                "price": execution_result.price,
                "pnl": execution_result.pnl,
            },
        }

    async def _execute_manual_close_payload(
        self,
        position: dict[str, Any],
        *,
        reason: str | None = None,
    ) -> dict[str, Any]:
        return await self._execute_direct_manual_close_payload(position, reason=reason)

    async def _refresh_db_position_prices(self, feature_vectors: dict) -> None:
        return await self.okx_sync_service.refresh_position_prices(feature_vectors)

    async def reconcile_exchange_positions(self) -> list[dict]:
        return await self.okx_sync_service.reconcile_exchange_positions()

    async def _log_exchange_sync_close_decision(
        self,
        session,
        pos,
        exit_price: float,
        realized_pnl: float,
        closed_at: datetime,
        reason: str,
        close_fill: dict[str, Any] | None = None,
        position_size_pct: float | None = None,
        reconcile_origin: str | None = None,
    ) -> int | None:
        """Complete the original exit decision or record an exchange-side close."""
        try:
            side = str(pos.side or "").lower()
            action = Action.CLOSE_SHORT if side == "short" else Action.CLOSE_LONG
            close_fill_safe = normalize_external_close_fill_evidence(close_fill)
            close_fraction = self._safe_float(position_size_pct, 1.0)
            close_fraction = min(max(close_fraction, 0.0), 1.0) or 1.0
            close_order_id = str(close_fill_safe.get("order_id") or "").strip()
            if close_order_id:
                resolution = await load_exit_decision_lineage(
                    session,
                    model_name=pos.model_name or ENSEMBLE_TRADER_NAME,
                    symbol=pos.symbol,
                    action=action.value,
                    is_paper=pos.execution_mode != "live",
                    execution_mode=pos.execution_mode,
                    close_order_id=close_order_id,
                )
                lineage = apply_exit_decision_lineage(
                    resolution,
                    close_order_id=close_order_id,
                    close_fill=close_fill_safe,
                    reconcile_origin=reconcile_origin or "external_okx_sync",
                    exit_price=exit_price,
                    realized_pnl=realized_pnl,
                    closed_at=closed_at,
                    entry_notional=self._safe_float(pos.entry_price, 0.0)
                    * self._safe_float(pos.quantity, 0.0),
                )
                if lineage is not None:
                    await session.flush()
                    return int(lineage["authoritative_decision_id"])
            repo = DecisionRepository(session)
            record = await repo.log_decision(
                {
                    "model_name": pos.model_name or ENSEMBLE_TRADER_NAME,
                    "symbol": pos.symbol,
                    "action": action.value,
                    "confidence": 1.0,
                    "reasoning": sanitize_text(reason),
                    "position_size_pct": close_fraction,
                    "suggested_leverage": pos.leverage or 1.0,
                    "stop_loss_pct": 0.0,
                    "take_profit_pct": 0.0,
                    "feature_snapshot": {
                        "source": "okx_position_reconcile",
                        "position_id": pos.id,
                        "entry_price": pos.entry_price,
                        "exit_price": exit_price,
                        "quantity": pos.quantity,
                        "side": pos.side,
                        "realized_pnl": realized_pnl,
                        "reconcile_origin": reconcile_origin or "external_okx_sync",
                    },
                    "raw_llm_response": {
                        "system_sync": True,
                        "source": "okx_position_reconcile",
                        "close_fill": close_fill_safe,
                        "reconcile_origin": reconcile_origin or "external_okx_sync",
                    },
                    "analysis_type": "execution_sync",
                    "is_paper": pos.execution_mode != "live",
                    "was_executed": True,
                    "executed_at": closed_at,
                    "execution_price": exit_price,
                    "execution_reason": None,
                    "outcome": (
                        "profit" if realized_pnl > 0 else "loss" if realized_pnl < 0 else "flat"
                    ),
                    "outcome_pnl_pct": (
                        realized_pnl / (pos.entry_price * pos.quantity) * 100
                        if pos.entry_price and pos.quantity
                        else 0.0
                    ),
                    "created_at": closed_at,
                }
            )
            await session.flush()
            return record.id
        except Exception as e:
            logger.warning(
                "failed to log exchange sync close decision",
                position_id=getattr(pos, "id", None),
                symbol=getattr(pos, "symbol", None),
                error=safe_error_text(e),
            )
            return None

    def _normalize_position_symbol(self, symbol: str | None) -> str:
        if not symbol:
            return ""
        normalized = str(symbol).split(":")[0]
        if normalized.endswith("-SWAP"):
            normalized = normalized[:-5]
        if "/" not in normalized and "-" in normalized:
            parts = normalized.split("-")
            if len(parts) >= 2:
                normalized = f"{parts[0]}/{parts[1]}"
        return normalized

    def _suspicious_new_symbol_reason(self, symbol: str | None) -> str | None:
        """Block exchange test/demo instruments from new-entry analysis and execution."""
        policy = getattr(self, "entry_suspicious_symbol", None)
        if policy is None:
            policy = EntrySuspiciousSymbolPolicy(self._normalize_position_symbol)
        return policy.reason(symbol)

    async def _enforce_sl_tp(
        self,
        feature_vectors: dict,
        *,
        open_positions: list[dict[str, Any]] | None = None,
    ) -> list[dict]:
        """Run hard protection and eligible paper profit locks before AI review."""
        loop = asyncio.get_running_loop()
        stage_started = loop.time()
        auto_closes: list[dict[str, Any]] = []
        blocking_risk_close = False
        paper_profit_locks: list[
            tuple[tuple[datetime, float], tuple[str, str, str], dict[str, Any]]
        ] = []
        last_attempts = getattr(self, "_paper_profit_lock_attempts", {})
        scan_time = datetime.now(UTC)
        if open_positions is None:
            open_positions = await self.okx_sync_service.get_open_positions_context()
        handled: set[tuple[str, str, str]] = set()
        for position in open_positions or []:
            if position.get("is_open", True) is False:
                continue
            model_name = str(position.get("model_name") or ENSEMBLE_TRADER_NAME)
            symbol = self._normalize_position_symbol(position.get("symbol"))
            side = str(position.get("side") or "").lower()
            key = (model_name, symbol, side)
            if not symbol or side not in {"long", "short"} or key in handled:
                continue
            handled.add(key)

            feature = feature_vectors.get(symbol) or feature_vectors.get(position.get("symbol"))
            position_price = self._safe_float(position.get("current_price"), 0.0)
            feature_price = self._safe_float(
                getattr(feature, "current_price", 0.0) if feature is not None else 0.0,
                0.0,
            )
            # Native mark and UPL are one valuation; public market features
            # may belong to a different execution environment.
            current_price = (
                position_price
                if "protection_trigger_price" in position and position_price > 0.0
                else feature_price or position_price
            )
            entry_price = self._safe_float(position.get("entry_price"), 0.0)
            if current_price <= 0.0 or entry_price <= 0.0:
                continue

            stop_loss = self._safe_float(position.get("stop_loss"), 0.0)
            take_profit = self._safe_float(position.get("take_profit"), 0.0)
            trigger_price = (
                self._safe_float(
                    position.get("protection_trigger_price"),
                    0.0,
                )
                or current_price
            )
            stop_crossed = bool(
                stop_loss
                and (
                    (side == "long" and trigger_price <= stop_loss)
                    or (side == "short" and trigger_price >= stop_loss)
                )
            )
            target_crossed = bool(
                take_profit
                and (
                    (side == "long" and trigger_price >= take_profit)
                    or (side == "short" and trigger_price <= take_profit)
                )
            )
            returns = [
                self._safe_float(
                    getattr(feature, name, 0.0) if feature is not None else 0.0,
                    0.0,
                )
                for name in ("returns_1", "returns_5", "returns_20")
            ]
            adverse_returns = [
                value
                for value in returns
                if (side == "long" and value < 0.0) or (side == "short" and value > 0.0)
            ]
            hold_minutes = self.position_time.position_age_minutes(
                position_open_time(position) or position.get("created_at")
            )
            current_unrealized = self._safe_float(position.get("unrealized_pnl"), 0.0)
            peak_state = self.position_profit_peaks.update(
                model_name=model_name,
                symbol=symbol,
                side=side,
                current_price=current_price,
                entry_price=entry_price,
                unrealized_pnl=current_unrealized,
                hold_minutes=hold_minutes,
                quantity=self._safe_float(position.get("quantity"), 0.0),
            )
            position_snapshot = dict(position)
            position_snapshot["symbol"] = symbol
            position_snapshot["side"] = side
            position_snapshot["current_price"] = current_price
            position_snapshot["peak_unrealized_pnl"] = self._safe_float(
                peak_state.get("peak_unrealized_pnl"), current_unrealized
            )
            canary_horizon = assess_paper_canary_position_horizon(position_snapshot)
            training_horizon = assess_paper_training_position_horizon(position_snapshot)

            close_action = Action.CLOSE_LONG if side == "long" else Action.CLOSE_SHORT
            trigger = (
                "stop_loss"
                if stop_crossed
                else "take_profit"
                if target_crossed
                else "dynamic_position_scan"
            )
            close_decision = DecisionOutput(
                model_name=model_name,
                symbol=symbol,
                action=close_action,
                confidence=0.0,
                reasoning="unified dynamic fee-after exit scan",
                position_size_pct=0.0,
                suggested_leverage=self._safe_float(position.get("leverage"), 1.0),
                stop_loss_pct=0.0,
                take_profit_pct=0.0,
                raw_response={
                    "fast_risk_trigger": trigger,
                    "forced_exit": bool(stop_crossed or target_crossed),
                    "close_evidence": {
                        "hard_risk": stop_crossed,
                        "paper_canary_horizon": canary_horizon,
                        "paper_training_horizon": training_horizon,
                        "continuation_deteriorated": bool(adverse_returns),
                        "peak_unrealized_pnl_usdt": position_snapshot["peak_unrealized_pnl"],
                    },
                },
                feature_snapshot=(
                    feature.to_dict()
                    if feature is not None and callable(getattr(feature, "to_dict", None))
                    else {"current_price": current_price}
                ),
            )
            assessment = apply_dynamic_exit(close_decision, [position_snapshot])
            execution_contract = evaluate_dynamic_exit_execution_contract(assessment)
            if not execution_contract["allowed"]:
                continue
            if trigger == "dynamic_position_scan" and not execution_contract["hard_risk"]:
                if (
                    not fast_profit_lock_eligible(close_decision.raw_response)
                    or self._get_model_execution_mode(model_name) != "paper"
                ):
                    continue
                trigger = FAST_PROFIT_LOCK_TRIGGER
                close_decision.raw_response["fast_risk_trigger"] = trigger

            close_fraction = assessment.close_fraction
            reason = assessment.reason
            execution_args = {
                "model_name": model_name,
                "symbol": symbol,
                "side": side,
                "position": position_snapshot,
                "decision": close_decision,
                "trigger": trigger,
                "reason": reason,
                "close_fraction": close_fraction,
                "entry_price": entry_price,
                "current_price": current_price,
            }
            if trigger == FAST_PROFIT_LOCK_TRIGGER:
                if ExitExecutionSingleFlightService.profit_lock_in_cooldown(
                    position_snapshot, scan_time
                ):
                    continue
                # Rotate the single profit-lock slot so repeated checks on one
                # position cannot crowd out peers with smaller close fractions.
                priority = (
                    last_attempts.get(key, datetime.min.replace(tzinfo=UTC)),
                    -close_fraction,
                )
                paper_profit_locks.append((priority, key, execution_args))
                continue

            logger.info(
                "dynamic position risk triggered",
                model=model_name,
                symbol=symbol,
                side=side,
                trigger=trigger,
                close_fraction=close_fraction,
                policy_version=assessment.policy_provenance.get("strategy_version"),
            )
            execution = await self._fast_risk_exit_execution_processor().execute(
                **execution_args,
            )
            if not execution.skipped and execution.auto_close is not None:
                auto_closes.append(execution.auto_close)
                if not getattr(execution, "tracking_unfilled_paper_close", False):
                    blocking_risk_close = True

        self._paper_profit_lock_attempts = {
            key: stamp for key, stamp in last_attempts.items() if key in handled
        }
        if not blocking_risk_close:
            paper_profit_locks.sort(key=lambda candidate: candidate[0])
            for attempt, (_, profit_lock_key, execution_args) in enumerate(paper_profit_locks[:2]):
                # A previous attempt may have spent part of this stage's budget.
                if attempt or auto_closes:
                    remaining = self.position_review_stage_timeout_seconds() - (
                        loop.time() - stage_started
                    )
                    if remaining < PAPER_PROFIT_LOCK_SECOND_ATTEMPT_MIN_SECONDS:
                        logger.info(
                            "fast paper profit lock deferred after earlier exit check",
                            symbol=profit_lock_key[1],
                            remaining_seconds=round(remaining, 3),
                        )
                        break
                self._paper_profit_lock_attempts[profit_lock_key] = datetime.now(UTC)
                started = loop.time()
                logger.info("fast paper profit lock started", symbol=profit_lock_key[1])
                execution = await self._fast_risk_exit_execution_processor().execute(
                    **execution_args,
                )
                logger.info(
                    "fast paper profit lock finished",
                    symbol=profit_lock_key[1],
                    duration_seconds=round(loop.time() - started, 3),
                    no_executable_quote=execution.profit_limit_has_no_quote,
                )
                if not execution.skipped and execution.auto_close is not None:
                    auto_closes.append(execution.auto_close)
                if not execution.profit_limit_has_no_quote:
                    break

        return auto_closes

    async def _review_open_positions(
        self,
        open_positions: list[dict],
        feature_vectors: dict,
        results: dict[str, Any] | None = None,
        round_decision_ids: set[int] | None = None,
        position_entry_pause_reason: str | None = None,
        max_groups_override: int | None = None,
        round_deadline_monotonic: float | None = None,
    ) -> tuple[list[tuple], set[tuple[str, str]]]:
        """For each model+symbol with open positions, ask AI to review and possibly act.

        Returns execution candidates plus position keys already handled by review.
        Exit decisions are submitted immediately so vulnerable positions are not
        left waiting while the rest of the portfolio is still being reviewed.
        """
        candidates: list[tuple[str, str, DecisionOutput, Any, int | None]] = []
        handled_keys: set[tuple[str, str]] = set()

        grouped = self.position_review_grouping.group(open_positions)
        if not grouped:
            return candidates, handled_keys

        review_time = datetime.now(UTC)
        grouped_items = [
            (key, positions)
            for key, positions in grouped.items()
            if not (
                len(positions) == 1
                and self._get_model_execution_mode(key[0]) == "paper"
                and ExitExecutionSingleFlightService.pending_full_native_close_within_retry(
                    positions[0],
                    review_time,
                )
            )
        ]
        if len(grouped_items) != len(grouped):
            logger.info(
                "position expert review skipped while tracking pending native close",
                deferred_count=len(grouped) - len(grouped_items),
            )
        if not grouped_items:
            return candidates, handled_keys
        replacement_params = DEFAULT_TRADING_PARAMS.position_replacement
        try:
            stronger_opportunity_context = await asyncio.wait_for(
                load_position_replacement_opportunity(
                    execution_mode=mode_manager.mode.value,
                    open_symbols={
                        str(position.get("symbol") or "")
                        for position in open_positions
                        if isinstance(position, dict)
                    },
                    max_age_seconds=replacement_params.opportunity_max_age_seconds,
                    limit=replacement_params.recent_decision_limit,
                ),
                timeout=replacement_params.load_timeout_seconds,
            )
        except Exception as exc:
            stronger_opportunity_context = {
                "available": False,
                "reason": "position_replacement_evidence_load_failed",
                "error_type": type(exc).__name__,
                "execution_scope": "paper_only",
                "production_permission": False,
                "creates_order": False,
                "can_increase_leverage": False,
            }
        if isinstance(results, dict):
            results["position_replacement_opportunity"] = stronger_opportunity_context
        portfolio_profit_context = self._portfolio_profit_protection_context(open_positions)
        market_regime_context = self._market_regime_context(feature_vectors)
        strategy_mode_context = await self._strategy_mode_context(
            self._get_model_execution_mode(ENSEMBLE_TRADER_NAME),
            market_regime_context,
            open_positions,
        )
        fast_scan = self._scan_position_review_groups(
            grouped_items,
            feature_vectors,
            portfolio_profit_context,
            strategy_mode_context,
        )
        cooldowns = getattr(self, "_position_review_routine_cooldowns", {})
        self._position_review_routine_cooldowns = {
            key: value for key, value in cooldowns.items() if key in grouped
        }
        cooldowns = self._position_review_routine_cooldowns
        now = asyncio.get_running_loop().time()

        def routine_review_allowed(item, scan) -> bool:
            key, positions = item
            identity = self._paper_residual_review_identity(key[0], positions, scan)
            previous = cooldowns.get(key)
            return (
                identity is None
                or previous is None
                or previous[0] != identity
                or now >= previous[1]
            )

        batch_selection = self._position_review_batch_policy().select(
            grouped_items,
            fast_scan,
            max_groups_override=max_groups_override,
            hard_max_groups_override=self._position_review_slow_group_capacity(
                round_deadline_monotonic
            ),
            defer_count_provider=self.position_review_defer_tracker.count,
            position_entry_pause_reason=position_entry_pause_reason,
            cursor=self._position_review_cursor,
            routine_review_allowed=routine_review_allowed,
        )
        grouped_items = batch_selection.selected_items
        self._position_review_cursor = batch_selection.next_cursor
        urgent_audit_items = []
        routine_audit_items = []
        tracker = self.position_review_defer_tracker
        for item in batch_selection.skipped_items:
            key = item[0]
            scan = fast_scan.get(key, {})
            if self._is_urgent_position_exit_scan(scan):
                tracker.apply_plan_count(key, tracker.count(key) + 1)
                urgent_audit_items.append(item)
            else:
                tracker.clear(key)
                routine_audit_items.append(item)
        for key, _ in grouped_items:
            if self._is_urgent_position_exit_scan(fast_scan.get(key, {})):
                tracker.apply_plan_count(key, tracker.count(key) + 1)
            else:
                tracker.clear(key)
        audit_items = urgent_audit_items + routine_audit_items
        if batch_selection.limited:
            logger.info(
                "position review batched",
                selected=len(grouped_items),
                total=batch_selection.total_groups,
                max_groups=batch_selection.max_groups,
                urgent_exit_forced=batch_selection.urgent_exit_count,
                deferred_exit_forced=batch_selection.deferred_exit_count,
                loss_watch_forced=batch_selection.loss_watch_count,
                profit_exit_forced=batch_selection.profit_exit_count,
                priority_selected=batch_selection.priority_selected_count,
                low_risk_residuals_on_cooldown=sum(
                    1
                    for item in batch_selection.skipped_items
                    if not routine_review_allowed(item, fast_scan.get(item[0], {}))
                ),
                fast_scan=[
                    {
                        "symbol": key[1],
                        "model": key[0],
                        "score": round(scan.get("priority_score", 0.0), 2),
                        "exit_score": round(scan.get("exit_score", 0.0), 2),
                        "add_score": round(scan.get("add_score", 0.0), 2),
                        "reason": scan.get("reason"),
                    }
                    for key, scan in sorted(
                        fast_scan.items(),
                        key=lambda item: item[1].get("priority_score", 0.0),
                        reverse=True,
                    )[:8]
                ],
            )
        for group_index, ((model_name, symbol), positions) in enumerate(grouped_items):
            group_deadline_monotonic = self._position_review_group_deadline(
                round_deadline_monotonic,
                len(grouped_items) - group_index,
            )
            group_timeout = self._position_review_stage_timeout_seconds(
                group_deadline_monotonic,
                strategy_context=strategy_mode_context,
                stage="position_review_group",
                symbol=symbol,
            )
            if round_deadline_monotonic is not None and group_timeout <= 0:
                self._append_position_review_budget_warning(
                    results=results,
                    stage="position_review_group",
                    symbol=symbol,
                    remaining_seconds=self._remaining_monotonic_seconds(round_deadline_monotonic),
                )
                break
            normalized_symbol = self._normalize_position_symbol(symbol)
            portfolio_symbol_context = self._portfolio_profit_protection_symbol_context(
                portfolio_profit_context,
                model_name,
                normalized_symbol or symbol,
                positions,
            )
            position_profit_peak_context = self._position_profit_peak_context(
                model_name,
                normalized_symbol or symbol,
                positions,
            )
            fv = feature_vectors.get(symbol) or feature_vectors.get(normalized_symbol)
            if fv is None:
                feature_timeout = self._position_review_stage_timeout_seconds(
                    group_deadline_monotonic,
                    fallback_timeout=AUTO_SCAN_FEATURE_FETCH_TIMEOUT_SECONDS,
                    strategy_context=strategy_mode_context,
                    stage="position_feature_refresh",
                    symbol=normalized_symbol or symbol,
                )
                if round_deadline_monotonic is not None and feature_timeout <= 0:
                    self._append_position_review_budget_warning(
                        results=results,
                        stage="position_feature_refresh",
                        symbol=normalized_symbol or symbol,
                        remaining_seconds=self._remaining_monotonic_seconds(
                            round_deadline_monotonic
                        ),
                    )
                    break
                try:
                    fv = await asyncio.wait_for(
                        self._get_feature_vector_snapshot(
                            normalized_symbol or symbol,
                            wait_for_sentiment=False,
                            block_on_remote_indicators=False,
                            block_on_remote_derivatives=False,
                            require_funding=True,
                        ),
                        timeout=feature_timeout,
                    )
                except TimeoutError:
                    budget_limited = feature_timeout < (
                        max(float(AUTO_SCAN_FEATURE_FETCH_TIMEOUT_SECONDS), 0.25) - 0.001
                    )
                    logger.warning(
                        "position review feature vector refresh timed out",
                        symbol=normalized_symbol or symbol,
                        model=model_name,
                        timeout_seconds=round(feature_timeout, 3),
                        budget_limited=budget_limited,
                    )
                    if budget_limited:
                        self._append_position_review_budget_warning(
                            results=results,
                            stage="position_feature_refresh",
                            symbol=normalized_symbol or symbol,
                            remaining_seconds=self._remaining_monotonic_seconds(
                                round_deadline_monotonic
                            ),
                        )
                        break
                    results.setdefault("warnings", []).append(
                        {
                            "model": model_name,
                            "symbol": normalized_symbol or symbol,
                            "warning": (
                                "持仓复盘中该币种行情刷新超时，系统已先跳过这一组并继续处理其他持仓；"
                                "下一轮会用最新行情重试。"
                            ),
                        }
                    )
                    fv = None
                except Exception as exc:
                    logger.debug(
                        "position review feature vector refresh failed",
                        symbol=normalized_symbol or symbol,
                        model=model_name,
                        error=safe_error_text(exc),
                    )
                    fv = None

            if fv is None:
                continue

            try:
                decision_timeout = self._position_review_stage_timeout_seconds(
                    group_deadline_monotonic,
                    strategy_context=strategy_mode_context,
                    stage="position_review_decision",
                    symbol=normalized_symbol or symbol,
                )
                if round_deadline_monotonic is not None and decision_timeout <= 0:
                    self._append_position_review_budget_warning(
                        results=results,
                        stage="position_review_decision",
                        symbol=normalized_symbol or symbol,
                        remaining_seconds=self._remaining_monotonic_seconds(
                            round_deadline_monotonic
                        ),
                    )
                    break
                decision_result = await asyncio.wait_for(
                    self.position_review_decision_service.decide(
                        PositionReviewDecisionRequest(
                            model_name=model_name,
                            symbol=symbol,
                            normalized_symbol=normalized_symbol,
                            feature_vector=fv,
                            open_positions=open_positions,
                            trading_mode=mode_manager.mode.value,
                            position_entry_pause_reason=position_entry_pause_reason,
                            market_regime_context=market_regime_context,
                            strategy_mode_context=strategy_mode_context,
                            portfolio_symbol_context=portfolio_symbol_context,
                            position_profit_peak_context=position_profit_peak_context,
                            stronger_opportunity_context=(stronger_opportunity_context),
                            analysis_deadline_monotonic=group_deadline_monotonic,
                            analysis_budget_seconds=group_timeout,
                        )
                    ),
                    timeout=decision_timeout,
                )
                if decision_result is None:
                    continue
                decision = decision_result.decision
            except TimeoutError:
                self._append_position_review_budget_warning(
                    results=results,
                    stage="position_review_decision",
                    symbol=normalized_symbol or symbol,
                    remaining_seconds=self._remaining_monotonic_seconds(round_deadline_monotonic),
                )
                logger.warning(
                    "position review decision timed out within round budget",
                    model=model_name,
                    symbol=symbol,
                    timeout_seconds=round(decision_timeout, 3),
                )
                remaining_seconds = self._remaining_monotonic_seconds(round_deadline_monotonic)
                if (
                    round_deadline_monotonic is not None
                    and remaining_seconds is not None
                    and remaining_seconds <= 1.5
                ):
                    break
                results.setdefault("warnings", []).append(
                    {
                        "model": model_name,
                        "symbol": normalized_symbol or symbol,
                        "warning": (
                            "持仓复盘中该币种决策超时，系统已先跳过这一组并继续处理其他持仓；"
                            "下一轮会结合最新持仓和行情重新复盘。"
                        ),
                    }
                )
                continue
            except Exception as e:
                logger.error(
                    "review position decide failed",
                    model=model_name,
                    symbol=symbol,
                    error=safe_error_text(e),
                )
                continue

            if not isinstance(decision, DecisionOutput):
                continue
            key = (model_name, symbol)
            self.position_review_defer_tracker.clear(key)
            identity = self._paper_residual_review_identity(
                model_name,
                positions,
                fast_scan.get(key, {}),
            )
            if identity is not None:
                cooldowns[key] = (
                    identity,
                    asyncio.get_running_loop().time() + 4 * self.position_loop_interval_seconds(),
                )
            self._attach_decision_timing(
                decision,
                decision_result.analysis_started,
                "position_review",
            )

            model_mode = self._get_model_execution_mode(model_name)
            decision_db_id = await self._log_decision(decision, is_paper=(model_mode == "paper"))
            self._decision_count += 1
            if decision_db_id is not None and round_decision_ids is not None:
                round_decision_ids.add(decision_db_id)

            handled_keys.add((model_name, self._normalize_position_symbol(symbol)))

            risk_alert = self.position_review_risk_alert_policy.build_alert(decision, positions)
            if risk_alert:
                self.position_review_risk_alert_policy.attach(decision, risk_alert)

            process_result = await self._await_position_review_post_decision_handoff(
                self.position_review_decision_processor.process(
                    decision=decision,
                    model_name=model_name,
                    symbol=symbol,
                    model_mode=model_mode,
                    decision_db_id=decision_db_id,
                    open_positions=open_positions,
                    feature_vector=fv,
                    position_entry_pause_reason=position_entry_pause_reason,
                    risk_alert=risk_alert,
                    results=results,
                ),
                symbol=symbol,
                model_name=model_name,
                decision=decision,
                decision_db_id=decision_db_id,
            )
            if process_result.handled:
                continue
            if process_result.candidate is not None:
                candidates.append(process_result.candidate)

        audit_budget = self._remaining_monotonic_seconds(round_deadline_monotonic)
        audit_timeout = min(5.0, audit_budget) if audit_budget is not None else 5.0
        # The caller still has to submit any returned candidates within the round budget.
        if not candidates and audit_items and audit_timeout > 0:
            try:
                async with asyncio.timeout(audit_timeout):
                    self._decision_count += (
                        await self.position_review_fast_scan_recorder.record_many(
                            skipped_items=audit_items,
                            fast_scan=fast_scan,
                            feature_vectors=feature_vectors,
                            portfolio_profit_context=portfolio_profit_context,
                            results=results,
                            round_decision_ids=round_decision_ids,
                            position_entry_pause_reason=position_entry_pause_reason,
                            update_defer_counts=False,
                        )
                    )
            except TimeoutError:
                logger.info("position fast-scan audit reached time budget", queued=len(audit_items))
        return candidates, handled_keys

    def _paper_residual_review_identity(
        self,
        model_name: str,
        positions: list[dict[str, Any]],
        scan: dict[str, Any],
    ) -> tuple[str, str] | None:
        if len(positions) != 1 or self._get_model_execution_mode(model_name) != "paper":
            return None
        position = positions[0]
        dynamic = self._safe_dict(scan.get("dynamic_exit_policy"))
        if (
            dynamic.get("current_management_contract_complete") is not True
            or dynamic.get("economic_exit_evidence_complete") is not True
            or dynamic.get("execution_cost_complete") is not True
            or dynamic.get("hard_risk")
            or dynamic.get("eligible")
            or self._safe_float(dynamic.get("lifecycle_closed_fraction"), 0.0) < 0.8
            or not 0 <= self._safe_float(dynamic.get("stop_risk_usage"), 1.0) < 0.5
            or not 0 <= self._safe_float(dynamic.get("profit_lock_target_gap"), 1.0) <= 1e-8
        ):
            return None
        notional = abs(self._safe_float(position.get("notional"), 0.0))
        identity = str(position.get("entry_exchange_order_id") or "")
        if not identity or not 0 < notional <= 10:
            return None
        return identity, str(position.get("side") or "")

    async def _await_position_review_post_decision_handoff(
        self,
        awaitable: Awaitable[Any],
        *,
        symbol: str,
        model_name: str,
        decision: DecisionOutput,
        decision_db_id: int | None,
    ) -> Any:
        """Finish post-AI position-review processing after a decision is logged.

        The position-review stage has a wall-clock timeout so a slow review
        cannot block the whole service forever.  Once a concrete long/short/exit
        decision has been logged, cancelling the post-processing coroutine would
        leave a visible entry decision with no risk result and no execution
        handoff.  At that point the correct boundary is to finish risk
        assessment and either hand the candidate to execution or persist the real
        blocking reason.
        """

        timeout_seconds = 90.0

        async def record_outer_cancellation(cancellation_count: int) -> None:
            reason = (
                "持仓复盘已经生成明确裁决，外层阶段超时保护已触发；"
                "系统继续完成风控复核和执行交接，避免已通过条件的开仓/平仓信号被中途丢弃。"
            )
            if decision_db_id is not None:
                await self._record_and_persist_decision_stage(
                    decision_db_id,
                    decision,
                    DecisionStage.RISK_CHECK,
                    DecisionStageStatus.PENDING,
                    reason,
                    {
                        "source": "position_review_post_decision_handoff",
                        "outer_cancellations": cancellation_count,
                    },
                )

        try:
            return await await_entry_execution_handoff(
                awaitable,
                symbol=symbol,
                model_name=model_name,
                action=decision.action.value,
                source="position_review_post_decision_handoff",
                timeout_seconds=timeout_seconds,
                on_outer_cancellation=record_outer_cancellation,
            )
        except HandoffTimeoutError as exc:
            reason = (
                "持仓复盘已生成明确裁决，但风控/执行交接在 "
                f"{exc.timeout_seconds:.0f} 秒内未收口；系统已释放本轮调度，"
                "不会继续无期等待，后续由订单对账确认最终结果。"
            )
            logger.error(
                "position review post-decision handoff timed out",
                symbol=symbol,
                model=model_name,
                action=decision.action.value,
                decision_id=decision_db_id,
                timeout_seconds=exc.timeout_seconds,
            )
            if decision_db_id is not None:
                timeout_data = {
                    "source": "position_review_post_decision_handoff",
                    "result_status": "unknown",
                    "handoff_timeout_seconds": exc.timeout_seconds,
                }
                await self._record_and_persist_decision_stage(
                    decision_db_id,
                    decision,
                    DecisionStage.RISK_CHECK,
                    DecisionStageStatus.UNKNOWN,
                    reason,
                    timeout_data,
                )
                await self._mark_decision_reason(decision_db_id, reason)
            return PositionReviewProcessResult(handled=True)

    def _position_review_priority_policy(self) -> PositionReviewPriorityPolicy:
        policy = getattr(self, "position_review_priority", None)
        if policy is not None:
            return policy

        def peak_key(model_name: str, symbol: str, side: str) -> Any:
            tracker = getattr(self, "position_profit_peaks", None)
            if tracker is not None:
                return tracker.key(model_name, symbol, side)
            return (model_name, self._normalize_position_symbol(symbol), side)

        def peak_states() -> dict[Any, dict[str, Any]]:
            tracker = getattr(self, "position_profit_peaks", None)
            peaks = getattr(tracker, "peaks", {})
            return peaks if isinstance(peaks, dict) else {}

        return PositionReviewPriorityPolicy(
            normalize_symbol=self._normalize_position_symbol,
            position_peak_key=peak_key,
            position_peaks_provider=peak_states,
        )

    def _scan_position_review_groups(
        self,
        grouped_items: list[tuple[tuple[str, str], list[dict]]],
        feature_vectors: dict[str, Any],
        portfolio_profit_context: dict[str, Any] | None = None,
        strategy_context: dict[str, Any] | None = None,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Fast pass over every open position before spending AI time.

        The score decides which position groups jump the AI queue. It is only a
        triage signal; final add/close actions still require the normal AI and
        risk checks.
        """
        return self._position_review_priority_policy().scan_groups(
            grouped_items,
            feature_vectors,
            portfolio_profit_context,
            strategy_context,
            aggregate_position_group=self._position_group_aggregator_policy().aggregate,
        )

    def _is_urgent_position_exit_scan(self, scan: dict[str, Any] | None) -> bool:
        return self._position_review_priority_policy().is_urgent_exit_scan(scan)

    def _position_review_batch_policy(self) -> PositionReviewBatchPolicy:
        policy = getattr(self, "position_review_batch", None)
        if policy is not None:
            return policy
        return PositionReviewBatchPolicy(
            urgent_exit_checker=self._is_urgent_position_exit_scan,
        )

    def _analysis_budget_policy(self) -> AnalysisBudgetPolicy:
        policy = getattr(self, "analysis_budget", None)
        if policy is not None:
            return policy
        return AnalysisBudgetPolicy(
            normalize_symbol=self._normalize_position_symbol,
            open_position_group_counter=self.entry_symbol_universe.open_position_group_count,
            portfolio_profit_context_provider=self._portfolio_profit_protection_context,
            position_review_scanner=self._scan_position_review_groups,
            urgent_exit_checker=self._is_urgent_position_exit_scan,
            default_model_name=ENSEMBLE_TRADER_NAME,
        )

    def _position_review_budget_context(
        self,
        open_positions: list[dict],
        feature_vectors: dict[str, Any],
        *,
        base_market_limit: int,
        run_position_analysis: bool,
        run_market_analysis: bool,
        new_pair_pause_reason: str | None = None,
        strategy_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Allocate slow AI work between position protection and new entries."""
        return self._analysis_budget_policy().context(
            open_positions,
            feature_vectors,
            base_market_limit=base_market_limit,
            run_position_analysis=run_position_analysis,
            run_market_analysis=run_market_analysis,
            new_pair_pause_reason=new_pair_pause_reason,
            strategy_context=strategy_context,
        )

    def _portfolio_profit_protection_policy(self) -> PortfolioProfitProtectionPolicy:
        policy = getattr(self, "portfolio_profit_protection", None)
        if policy is not None:
            return policy
        return PortfolioProfitProtectionPolicy(
            normalize_symbol=self._normalize_position_symbol,
            default_model_name=ENSEMBLE_TRADER_NAME,
        )

    def _portfolio_profit_protection_context(self, open_positions: list[dict]) -> dict[str, Any]:
        """Build a portfolio-level floating-profit context for AI lock-profit review."""
        return self._portfolio_profit_protection_policy().context(open_positions)

    def _portfolio_profit_protection_symbol_context(
        self,
        context: dict[str, Any],
        model_name: str,
        symbol: str,
        positions: list[dict] | None = None,
    ) -> dict[str, Any]:
        return self._portfolio_profit_protection_policy().symbol_context(
            context,
            model_name,
            symbol,
            positions,
        )

    def _position_profit_peak_context_policy(self) -> PositionProfitPeakContextPolicy:
        policy = getattr(self, "position_profit_peak_context", None)
        if policy is not None:
            return policy

        def peak_key(model_name: str, symbol: str, side: str) -> Any:
            tracker = getattr(self, "position_profit_peaks", None)
            if tracker is not None:
                return tracker.key(model_name, symbol, side)
            return "|".join([str(model_name or ENSEMBLE_TRADER_NAME), str(symbol or ""), side])

        def peaks() -> dict[Any, dict[str, Any]]:
            tracker = getattr(self, "position_profit_peaks", None)
            values = getattr(tracker, "peaks", {})
            return values if isinstance(values, dict) else {}

        return PositionProfitPeakContextPolicy(
            normalize_symbol=self._normalize_position_symbol,
            aggregate_position_group=self._position_group_aggregator_policy().aggregate,
            position_peak_key=peak_key,
            position_peaks_provider=peaks,
            default_model_name=ENSEMBLE_TRADER_NAME,
        )

    def _position_group_aggregator_policy(self) -> PositionGroupAggregator:
        policy = getattr(self, "position_group_aggregator", None)
        if policy is not None:
            return policy
        policy = PositionGroupAggregator(
            normalize_symbol=self._normalize_position_symbol,
            float_parser=self._safe_float,
            default_model_name=ENSEMBLE_TRADER_NAME,
        )
        self.position_group_aggregator = policy
        return policy

    def _position_profit_peak_context(
        self,
        model_name: str,
        symbol: str,
        positions: list[dict] | None,
    ) -> dict[str, Any]:
        """Expose per-position floating-profit peak to the AI evidence layer."""
        return self._position_profit_peak_context_policy().context(
            model_name,
            symbol,
            positions,
        )

    def _attach_execution_leverage_summary(
        self,
        decision: DecisionOutput,
        result: ExecutionResult,
        ai_requested_leverage: float,
    ) -> None:
        """Store AI/OKX/actual leverage in the decision and execution payloads."""
        raw_result = self._safe_dict(result.raw_response)
        leverage_check = self._safe_dict(raw_result.get("leverage_check"))
        status = getattr(getattr(result, "status", None), "value", None)
        actual_raw = leverage_check.get("actual_leverage")
        if actual_raw is None and status in {"filled", "partially_filled", "pending"}:
            actual_raw = leverage_check.get("target_leverage")
        actual = (
            self._safe_float(actual_raw, float("nan")) if actual_raw is not None else float("nan")
        )
        okx_max = self._safe_float(
            leverage_check.get("okx_max_leverage") or leverage_check.get("max_leverage"),
            0.0,
        )
        target = self._safe_float(
            leverage_check.get("target_leverage") or decision.suggested_leverage,
            ai_requested_leverage,
        )
        summary: dict[str, Any] = {
            "ai_suggested_leverage": round(float(ai_requested_leverage or 1.0), 4),
            "okx_max_leverage": round(float(okx_max), 4) if okx_max > 0 else None,
            "target_leverage": round(float(target), 4) if target > 0 else None,
            "actual_leverage": round(float(actual), 4) if actual > 0 else None,
            "execution_status": status,
        }
        raw = self._safe_dict(decision.raw_response)
        raw["execution_leverage"] = summary
        decision.raw_response = raw
        raw_result["execution_leverage"] = summary
        result.raw_response = raw_result
        if actual > 0:
            decision.suggested_leverage = actual

    async def _get_open_positions_context(self) -> list[dict]:
        return await self.okx_sync_service.get_open_positions_context()

    async def _get_local_open_positions_context(
        self,
        *,
        strict: bool = False,
    ) -> list[dict]:
        loader = getattr(self.okx_sync_service, "get_local_open_positions_context", None)
        if loader is None:
            return []
        try:
            return await loader(strict=strict)
        except TypeError:
            if strict:
                raise
            return await loader()

    async def _open_positions_context_for_round(self, analysis_scope: str) -> list[dict]:
        if analysis_scope != "market":
            if self._okx_authoritative_sync_context_is_usable_for_market_scan():
                try:
                    positions = await asyncio.wait_for(
                        self._get_local_open_positions_context(strict=True),
                        timeout=OPEN_POSITIONS_CONTEXT_TIMEOUT_SECONDS,
                    )
                except TimeoutError:
                    positions = self._cached_open_positions_context(ignore_age=True) or []
                    logger.warning(
                        "local open positions context timed out after fresh authoritative sync; using cache",
                        scope=analysis_scope,
                        timeout_seconds=OPEN_POSITIONS_CONTEXT_TIMEOUT_SECONDS,
                        cached_count=len(positions),
                    )
                except Exception as exc:
                    logger.warning(
                        "failed to load local positions after fresh authoritative sync; falling back to OKX",
                        scope=analysis_scope,
                        error=safe_error_text(exc),
                    )
                else:
                    self._remember_open_positions_context(positions)
                    return positions
            try:
                positions = await asyncio.wait_for(
                    self._get_open_positions_context(),
                    timeout=OPEN_POSITIONS_CONTEXT_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                positions = self._cached_open_positions_context(ignore_age=True) or []
                logger.warning(
                    "open positions context timed out; using last cached context",
                    scope=analysis_scope,
                    timeout_seconds=OPEN_POSITIONS_CONTEXT_TIMEOUT_SECONDS,
                    cached_count=len(positions),
                )
            self._remember_open_positions_context(positions)
            return positions

        cached = self._cached_open_positions_context()
        if cached is not None:
            self._schedule_open_positions_context_refresh()
            return cached

        task = getattr(self, "_open_positions_context_refresh_task", None)
        if task is not None and not task.done():
            fallback = self._cached_open_positions_context(ignore_age=True)
            if fallback is not None:
                return fallback

        if self._okx_authoritative_sync_context_is_usable_for_market_scan():
            try:
                local_positions = await asyncio.wait_for(
                    self._get_local_open_positions_context(strict=True),
                    timeout=OPEN_POSITIONS_CONTEXT_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                logger.warning(
                    "local open positions context timed out for market scan; using cache",
                    timeout_seconds=OPEN_POSITIONS_CONTEXT_TIMEOUT_SECONDS,
                )
                fallback = self._cached_open_positions_context(ignore_age=True)
                if fallback is not None:
                    return fallback
                logger.warning("no cached open positions context after timeout")
            except Exception as exc:
                logger.warning(
                    "failed to load local open positions for market scan; falling back to OKX",
                    error=safe_error_text(exc),
                )
            else:
                self._remember_open_positions_context(local_positions)
                self._schedule_open_positions_context_refresh()
                return local_positions

        try:
            positions = await asyncio.wait_for(
                self._get_open_positions_context(),
                timeout=OPEN_POSITIONS_CONTEXT_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.warning(
                "authoritative open positions context timed out for market scan",
                timeout_seconds=OPEN_POSITIONS_CONTEXT_TIMEOUT_SECONDS,
            )
            positions = self._cached_open_positions_context(ignore_age=True) or []
        self._remember_open_positions_context(positions)
        return positions

    def _okx_authoritative_sync_context_is_usable_for_market_scan(self) -> bool:
        payload = self._okx_authoritative_sync_status_payload()
        status = str(payload.get("status") or "").lower()
        if status not in {"ok", "degraded"}:
            return False
        if int(payload.get("last_requires_attention_count") or 0) > 0:
            return False
        if not payload.get("fresh_success_available"):
            return False
        return True

    def _remember_open_positions_context(self, positions: list[dict] | None) -> None:
        if positions is None:
            return
        self._open_positions_context_cache = {
            "created_at": datetime.now(UTC),
            "positions": [dict(position) for position in positions if isinstance(position, dict)],
        }

    def _cached_open_positions_context(
        self,
        *,
        ignore_age: bool = False,
    ) -> list[dict] | None:
        cache = getattr(self, "_open_positions_context_cache", None)
        if not isinstance(cache, dict):
            return None
        created_at = cache.get("created_at")
        positions = cache.get("positions")
        if not isinstance(created_at, datetime) or not isinstance(positions, list):
            return None
        if not ignore_age:
            age_seconds = (datetime.now(UTC) - created_at).total_seconds()
            if age_seconds > MARKET_OPEN_POSITIONS_CONTEXT_TTL_SECONDS:
                return None
        return [dict(position) for position in positions if isinstance(position, dict)]

    def _schedule_open_positions_context_refresh(self) -> None:
        task = getattr(self, "_open_positions_context_refresh_task", None)
        if task is not None and not task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def refresh() -> None:
            positions = await self._get_open_positions_context()
            self._remember_open_positions_context(positions)

        task = loop.create_task(refresh())
        self._open_positions_context_refresh_task = task
        task.add_done_callback(_consume_task_result)

    async def _strategy_context_account_equity(self, mode: str) -> float:
        selected_mode = "live" if mode == "live" else "paper"
        if _analysis_scope_context.get() in {"market", "position"}:
            cached_snapshot = self.peek_okx_balance_snapshot_for_mode(selected_mode)
            if cached_snapshot:
                self._last_strategy_context_account_equity_source = "cached_okx_balance_snapshot"
                return max(tradeable_balance_from_snapshot(cached_snapshot), 0.0)
            current_context = getattr(self, "_current_strategy_mode_context", None)
            if isinstance(current_context, dict):
                previous_equity = self._safe_float(current_context.get("account_equity"), 0.0)
                if previous_equity > 0:
                    self._last_strategy_context_account_equity_source = "previous_strategy_context"
                    return previous_equity
            self._schedule_okx_balance_snapshot_refresh_for_new_pair_pause(selected_mode)
            self._last_strategy_context_account_equity_source = (
                "no_cached_balance_background_refresh"
            )
            return 0.0
        balance = await self.allocated_order_balance(selected_mode)
        self._last_strategy_context_account_equity_source = "fresh_okx_balance_snapshot"
        return max(float(balance or 0.0), 0.0)

    def _get_model_execution_mode(self, model_name: str) -> str:
        """Return the execution_mode for a model. Defaults to 'paper'."""
        if model_name == ENSEMBLE_TRADER_NAME:
            return mode_manager.mode.value
        if model_name in self._model_execution_modes:
            return self._model_execution_modes[model_name]
        for cfg in settings.ai_models:
            if cfg.get("name") == model_name:
                return cfg.get("execution_mode", "paper")
        return "paper"

    def _okx_balance_snapshot_for_new_pair_pause_context(
        self,
        model_mode: str,
    ) -> dict[str, Any] | None:
        """Use only cached OKX balance for scan-pause checks.

        A cold or slow OKX balance request must not turn into a global
        market-scan pause. Execution sizing and order submission still fetch or
        validate balance before any real order can be sent.
        """

        try:
            return self.peek_okx_balance_snapshot_for_mode(model_mode, allow_stale=True)
        except Exception as exc:
            logger.warning(
                "failed to read cached OKX balance snapshot for new-pair pause context",
                mode=model_mode,
                error=safe_error_text(exc),
            )
            return None

    def _schedule_okx_balance_snapshot_refresh_for_new_pair_pause(self, model_mode: str) -> None:
        try:
            self._schedule_okx_balance_snapshot_refresh(model_mode)
        except Exception as exc:
            logger.debug(
                "failed to schedule OKX balance refresh for new-pair pause context",
                mode=model_mode,
                error=safe_error_text(exc),
            )

    async def _new_pair_analysis_pause_reason(
        self,
        model_name: str,
        open_positions: list[dict] | None = None,
        allow_background_refresh: bool = False,
    ) -> str | None:
        """Pause new-symbol AI analysis when balance/risk no longer allows entries."""
        breaker = self.risk_engine.circuit_breaker
        if breaker.is_open:
            state = breaker.get_state()
            return f"风险熔断已开启，暂停分析新的交易对。原因：{state.get('tripped_reason') or '触发风险阈值'}"

        okx_sync_reason = self._okx_authoritative_sync_entry_block_reason()
        if okx_sync_reason:
            # For transient OKX sync issues (like circuit breaker, API key temporary errors),
            # allow market scan to continue as read-only observation; execution gate will
            # still recheck authoritative state immediately before any order submission.
            # Treat OKX API errors 50001, 50119, and circuit-related issues as advisory-only
            # for market analysis, not hard blockers.
            is_transient_okx_error = any(
                pattern in str(okx_sync_reason).lower()
                for pattern in ["circuit", "50001", "50119", "api key", "private service"]
            )
            if is_transient_okx_error:
                payload = self._okx_authoritative_sync_status_payload()
                if payload.get("fresh_success_available") is True:
                    logger.warning(
                        "OKX transient error is advisory for market scan (execution gate will recheck)",
                        reason=okx_sync_reason,
                        last_success_at=payload.get("last_success_at"),
                        fresh_success_available=True,
                    )
                    okx_sync_reason = None
            elif allow_background_refresh:
                # Market rounds are read-only observation/training work. Keep
                # them running after a transient current-position sync failure;
                # the execution policy below still performs the hard
                # authoritative check immediately before any order.
                payload = self._okx_authoritative_sync_status_payload()
                if (
                    payload.get("fresh_success_available") is True
                    and int(payload.get("last_requires_attention_count") or 0) == 0
                ):
                    logger.warning(
                        "OKX current-position sync issue is advisory for read-only market scan",
                        reason=okx_sync_reason,
                        last_success_at=payload.get("last_success_at"),
                    )
                    okx_sync_reason = None
            if okx_sync_reason:
                return okx_sync_reason

        model_mode = self._get_model_execution_mode(model_name)
        credential_presence = self._okx_credential_presence(model_mode)
        if model_mode == "live" and not credential_presence["configured"]:
            missing = ", ".join(credential_presence["missing_fields"])
            return f"实盘 OKX 凭据未配置完整，暂停新市场分析和新开仓。缺少字段：{missing}。"
        cache_key = self._new_pair_pause_context_cache_key(
            model_name=model_name,
            model_mode=model_mode,
            open_positions=open_positions or [],
        )
        cached_reason = self._cached_new_pair_pause_context_reason(cache_key)
        if cached_reason is not None:
            return cached_reason

        if allow_background_refresh:
            return None

        return await self._refresh_new_pair_pause_context_reason(
            cache_key=cache_key,
            model_name=model_name,
            model_mode=model_mode,
            open_positions=open_positions or [],
        )

    async def _refresh_new_pair_pause_context_reason(
        self,
        *,
        cache_key: tuple[Any, ...],
        model_name: str,
        model_mode: str,
        open_positions: list[dict],
    ) -> str | None:
        okx_snapshot = self._okx_balance_snapshot_for_new_pair_pause_context(model_mode)
        if not okx_snapshot:
            self._schedule_okx_balance_snapshot_refresh_for_new_pair_pause(model_mode)
            logger.warning(
                "OKX balance snapshot unavailable for scan pause check; market scan continues",
                mode=model_mode,
                policy="advisory_cache_miss_execution_gate_will_recheck",
            )
            self._remember_new_pair_pause_context_reason(cache_key, None)
            return None
        okx_available = tradeable_balance_from_snapshot(okx_snapshot)
        okx_allocatable = allocatable_balance_from_snapshot(okx_snapshot)
        if okx_allocatable <= 0:
            reason = "未获取到 OKX 账户权益或余额，暂停分析新的交易对。"
            self._remember_new_pair_pause_context_reason(cache_key, reason)
            return reason
        if okx_available <= 0:
            reason = f"OKX 没有可交易余额：当前可用 {okx_available:.2f} USDT，暂停分析新的交易对。"
            self._remember_new_pair_pause_context_reason(cache_key, reason)
            return reason
        self._remember_new_pair_pause_context_reason(cache_key, None)
        return None

    def _schedule_new_pair_pause_context_refresh(
        self,
        *,
        cache_key: tuple[Any, ...],
        model_name: str,
        model_mode: str,
        open_positions: list[dict],
    ) -> None:
        task = getattr(self, "_new_pair_pause_context_refresh_task", None)
        if task is not None and not task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def refresh() -> None:
            await self._refresh_new_pair_pause_context_reason(
                cache_key=cache_key,
                model_name=model_name,
                model_mode=model_mode,
                open_positions=open_positions,
            )

        task = loop.create_task(refresh())
        self._new_pair_pause_context_refresh_task = task
        task.add_done_callback(_consume_task_result)

    def _new_pair_pause_context_cache_key(
        self,
        *,
        model_name: str,
        model_mode: str,
        open_positions: list[dict],
    ) -> tuple[Any, ...]:
        normalized_positions = sorted(
            (
                self._normalize_position_symbol(position.get("symbol")),
                str(position.get("side") or "").lower(),
            )
            for position in open_positions
            if isinstance(position, dict) and position.get("is_open", True)
        )
        return (
            str(model_name or ""),
            "live" if model_mode == "live" else "paper",
            tuple(normalized_positions),
        )

    def _cached_new_pair_pause_context_reason(self, cache_key: tuple[Any, ...]) -> str | None:
        cache = getattr(self, "_new_pair_pause_context_cache", None)
        if not isinstance(cache, dict):
            return None
        entry = cache.get(cache_key)
        if not isinstance(entry, dict):
            return None
        created_at = entry.get("created_at")
        if not isinstance(created_at, datetime):
            return None
        age_seconds = (datetime.now(UTC) - created_at).total_seconds()
        if age_seconds > NEW_PAIR_PAUSE_CONTEXT_TTL_SECONDS:
            return None
        reason = entry.get("reason")
        return str(reason) if reason else ""

    def _remember_new_pair_pause_context_reason(
        self,
        cache_key: tuple[Any, ...],
        reason: str | None,
    ) -> None:
        self._new_pair_pause_context_cache = {
            cache_key: {
                "created_at": datetime.now(UTC),
                "reason": reason or "",
            }
        }

    async def _record_new_pair_pause_state(self, model_name: str, reason: str | None) -> None:
        previous = self._new_pair_pause_reasons.get(model_name)
        if reason:
            if previous != reason:
                self._new_pair_pause_reasons[model_name] = reason
                await self._log_risk_event(
                    "new_pair_analysis_paused",
                    "ALL",
                    f"{reason} 系统动作：暂停分析新的交易对；已有持仓继续复盘、止盈止损和平仓处理。完成结果：暂停已生效。",
                    model_name,
                    severity="warn",
                )
            return

        if previous:
            self._new_pair_pause_reasons.pop(model_name, None)
            await self._log_risk_event(
                "new_pair_analysis_resumed",
                "ALL",
                "余额或风险状态已恢复，系统动作：恢复分析新的交易对。完成结果：新交易对分析已重新开启。",
                model_name,
                severity="warn",
            )

    async def _record_entry_pause_state(self, model_name: str, reason: str | None) -> None:
        """Persist the execution-only entry pause independently of analysis."""

        reasons = getattr(self, "_entry_pause_reasons", None)
        if not isinstance(reasons, dict):
            reasons = {}
            self._entry_pause_reasons = reasons
        previous = reasons.get(model_name)
        if reason:
            if previous != reason:
                reasons[model_name] = reason
                await self._log_risk_event(
                    "new_entry_execution_paused",
                    "ALL",
                    f"{reason} 系统动作：继续采集行情、特征和模型分析，但禁止新开仓和新订单提交。",
                    model_name,
                    severity="warn",
                )
            return

        if previous:
            reasons.pop(model_name, None)
            await self._log_risk_event(
                "new_entry_execution_resumed",
                "ALL",
                "账户执行暂停已解除；系统继续保留全部风控和订单前校验后恢复新开仓资格。",
                model_name,
                severity="warn",
            )

    def _refresh_model_modes(self) -> None:
        """Rebuild model_name -> execution_mode mapping from current settings."""
        self._model_execution_modes = {ENSEMBLE_TRADER_NAME: mode_manager.mode.value}
        for cfg in settings.ai_models:
            self._model_execution_modes[cfg.get("name", "")] = cfg.get("execution_mode", "paper")

    def _has_live_models(self) -> bool:
        return mode_manager.mode.value == "live" or any(
            cfg.get("execution_mode", "paper") == "live" for cfg in settings.ai_models
        )

    async def _get_okx_executor_for_mode(self, mode: str) -> OKXExecutor:
        """Return the OKX executor for paper/demo or live/real mode."""
        selected_mode = "live" if mode == "live" else "paper"
        attribute_name = "_okx_live" if selected_mode == "live" else "_okx_paper"
        executor = getattr(self, attribute_name, None)
        if executor is not None:
            return executor
        tasks = getattr(self, "_okx_executor_init_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._okx_executor_init_tasks = tasks
        existing_task = tasks.get(selected_mode)
        if isinstance(existing_task, asyncio.Task) and not existing_task.done():
            return await asyncio.shield(existing_task)
        locks = getattr(self, "_okx_executor_init_locks", None)
        if not isinstance(locks, dict):
            locks = {}
            self._okx_executor_init_locks = locks
        init_lock = locks.setdefault(selected_mode, asyncio.Lock())

        async def initialize_once() -> OKXExecutor:
            async with init_lock:
                current = getattr(self, attribute_name, None)
                if current is not None:
                    return current
                candidate = OKXExecutor(
                    mode=selected_mode,
                    load_markets_on_initialize=False,
                )
                # Publish only after initialize succeeds. A cancelled or failed
                # initialization must not leave a half-ready executor in service.
                try:
                    await candidate.initialize()
                except BaseException:
                    try:
                        await candidate.shutdown()
                    except BaseException as cleanup_exc:
                        logger.warning(
                            "failed to clean up cancelled OKX executor initialization",
                            mode=selected_mode,
                            error=safe_error_text(cleanup_exc, limit=180),
                        )
                    raise
                setattr(self, attribute_name, candidate)
                return candidate

        task = asyncio.create_task(initialize_once())
        tasks[selected_mode] = task
        try:
            return await task
        finally:
            if tasks.get(selected_mode) is task:
                tasks.pop(selected_mode, None)

    async def _shadow_execution_cost_facts(self, mode: str) -> dict[str, Any]:
        """Read current account fee facts through the shared executor."""

        executor = await asyncio.wait_for(
            self._get_okx_executor_for_mode(mode),
            timeout=MARKET_EXECUTION_COST_FACTS_TIMEOUT_SECONDS,
        )
        return await asyncio.wait_for(
            executor.fetch_account_fee_snapshot(),
            timeout=MARKET_EXECUTION_COST_FACTS_TIMEOUT_SECONDS,
        )

    async def _fresh_execution_cost_facts(self, mode: str) -> dict[str, Any]:
        """Read account fee facts on an isolated connection after contention.

        Public market fan-out can keep the long-lived executor busy long enough
        to make a private fee request miss the round deadline.  A short-lived
        read-only executor gives the fee snapshot an independent connection;
        it never submits orders and is always closed before returning.
        """

        selected_mode = "live" if mode == "live" else "paper"
        fallback = OKXExecutor(
            mode=selected_mode,
            load_markets_on_initialize=False,
        )
        try:
            await fallback.initialize()
            return await fallback.fetch_account_fee_snapshot()
        finally:
            try:
                await fallback.shutdown()
            except Exception as exc:
                logger.debug(
                    "isolated OKX fee executor shutdown failed",
                    mode=selected_mode,
                    error=safe_error_text(exc),
                )

    async def _market_execution_cost_facts(self, mode: str) -> dict[str, Any]:
        """Read authoritative fee facts for market analysis and shadow settlement."""

        try:
            facts = await self._shadow_execution_cost_facts(mode)
            if isinstance(facts, dict) and facts.get("account_fee_received_at"):
                return facts
            raise RuntimeError("account_fee_receipt_missing")
        except Exception as exc:
            logger.warning(
                "fetch market execution cost facts failed",
                mode=mode,
                error=safe_error_text(exc),
            )
            try:
                fallback = await asyncio.wait_for(
                    self._fresh_execution_cost_facts(mode),
                    timeout=MARKET_EXECUTION_COST_FACTS_FALLBACK_TIMEOUT_SECONDS,
                )
            except Exception as fallback_exc:
                logger.warning(
                    "isolated market execution cost facts fallback failed",
                    mode=mode,
                    original_error=safe_error_text(exc),
                    error=safe_error_text(fallback_exc),
                )
                return {}
            if not isinstance(fallback, dict) or not fallback.get("account_fee_received_at"):
                logger.warning(
                    "isolated market execution cost facts fallback incomplete",
                    mode=mode,
                    original_error=safe_error_text(exc),
                )
                return {}
            logger.info(
                "isolated market execution cost facts fallback succeeded",
                mode=mode,
                original_error=safe_error_text(exc),
            )
            return fallback

    async def _get_okx_available_balance_for_mode(self, mode: str) -> float | None:
        """Return the actual OKX free USDT balance used to cap new entries."""
        return await self.account_accounting_service.okx_available_balance_for_mode(mode)

    def _okx_balance_snapshot_lock_for_mode(self, mode: str) -> asyncio.Lock:
        locks = getattr(self, "_okx_balance_snapshot_locks", None)
        if not isinstance(locks, dict):
            locks = {}
            self._okx_balance_snapshot_locks = locks
        return locks.setdefault(mode, asyncio.Lock())

    def _cached_okx_balance_snapshot(
        self,
        mode: str,
        *,
        max_age_seconds: float,
        stale_reason: str | None = None,
        include_error: bool = False,
    ) -> dict[str, Any] | None:
        cache = getattr(self, "_okx_balance_snapshot_cache", None)
        if not isinstance(cache, dict):
            return None
        cached = cache.get(mode)
        if not isinstance(cached, dict):
            return None
        if (
            cached.get("invalidated") is True
            and max_age_seconds <= OKX_BALANCE_SNAPSHOT_FRESH_SECONDS
        ):
            return None
        fetched_at = cached.get("fetched_at")
        if not isinstance(fetched_at, datetime):
            return None
        age = (datetime.now(UTC) - fetched_at).total_seconds()
        if age > max_age_seconds:
            return None
        snapshot = dict(cached.get("snapshot") or {})
        if not snapshot:
            return None
        if cached.get("invalidated") is True:
            snapshot["stale"] = True
            snapshot["stale_age_seconds"] = round(max(age, 0.0), 3)
            snapshot["stale_reason"] = "balance_invalidated_after_execution"
        if stale_reason is not None:
            snapshot["stale"] = True
            snapshot["stale_age_seconds"] = round(age, 3)
            snapshot["stale_reason"] = stale_reason
            if include_error:
                snapshot["error"] = stale_reason
            logger.warning(
                "using cached OKX balance snapshot",
                mode=mode,
                age_seconds=round(age, 3),
                reason=stale_reason,
            )
        return snapshot

    def _remember_okx_balance_snapshot_for_mode(
        self,
        mode: str,
        snapshot: Any,
    ) -> dict[str, Any] | None:
        if not balance_snapshot_verified(snapshot):
            return None
        selected_mode = "live" if mode == "live" else "paper"
        cache = getattr(self, "_okx_balance_snapshot_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._okx_balance_snapshot_cache = cache
        stored = {
            key: value
            for key, value in snapshot.items()
            if key not in {"stale", "stale_age_seconds", "stale_reason", "error"}
        }
        cache[selected_mode] = {
            "snapshot": stored,
            "fetched_at": datetime.now(UTC),
        }
        return dict(stored)

    def _invalidate_okx_balance_snapshot_cache_for_mode(self, mode: str) -> None:
        selected_mode = "live" if mode == "live" else "paper"
        cache = getattr(self, "_okx_balance_snapshot_cache", None)
        cached = cache.get(selected_mode) if isinstance(cache, dict) else None
        if isinstance(cached, dict):
            # Keep the last verified fact for bounded intermediate recovery.
            # It is no longer fresh; submission still fetches native balance.
            cached["invalidated"] = True

    def _invalidate_okx_balance_snapshot_cache_for_model(self, model_name: str | None) -> None:
        selected_mode = mode_manager.mode.value
        model_modes = getattr(self, "_model_execution_modes", None)
        if isinstance(model_modes, dict):
            mapped_mode = model_modes.get(str(model_name or ""))
            if mapped_mode in {"paper", "live"}:
                selected_mode = mapped_mode
        self._invalidate_okx_balance_snapshot_cache_for_mode(selected_mode)

    async def _get_okx_balance_snapshot_for_mode(
        self,
        mode: str,
        *,
        allow_stale_while_refresh: bool = True,
    ) -> dict[str, Any] | None:
        """Return OKX USDT balance fields for allocation and order sizing."""
        selected_mode = "live" if mode == "live" else "paper"

        def cached_snapshot(reason: str) -> dict[str, Any] | None:
            return self._cached_okx_balance_snapshot(
                selected_mode,
                max_age_seconds=OKX_BALANCE_SNAPSHOT_STALE_SECONDS,
                stale_reason=reason,
                include_error=True,
            )

        async def fresh_executor_snapshot(reason: str) -> dict[str, Any] | None:
            """Fallback matching the settings connection test path.

            The long-lived trading executor can occasionally be busy or stuck in a
            CCXT request while a brand-new OKX client succeeds. Do one isolated
            balance pull before treating the account as unavailable.
            """
            if is_okx_temporary_service_error(reason):
                logger.info(
                    "fresh OKX balance fallback suppressed during private API outage",
                    mode=selected_mode,
                )
                return None
            fallback = OKXExecutor(mode=selected_mode, load_markets_on_initialize=False)
            try:
                await asyncio.wait_for(fallback.initialize(), timeout=12.0)
                snapshot = await self._fetch_okx_balance_snapshot_with_transient_retry(
                    fallback,
                    selected_mode,
                    timeout_seconds=10.0,
                )
                remembered = self._remember_okx_balance_snapshot_for_mode(selected_mode, snapshot)
                if remembered is None:
                    logger.warning(
                        "fresh OKX balance snapshot fallback returned error",
                        mode=selected_mode,
                        original_reason=reason,
                        error=safe_error_text(
                            snapshot.get("error")
                            if isinstance(snapshot, dict)
                            else "empty snapshot"
                        ),
                    )
                    return None
                snapshot = remembered
                snapshot["fallback_executor"] = True
                snapshot["fallback_reason"] = reason
                logger.warning(
                    "fresh OKX balance snapshot fallback succeeded",
                    mode=selected_mode,
                    original_reason=reason,
                )
                return snapshot
            except TimeoutError:
                logger.warning(
                    "fresh OKX balance snapshot fallback timed out",
                    mode=selected_mode,
                    original_reason=reason,
                )
                return None
            except Exception as exc:
                logger.warning(
                    "fresh OKX balance snapshot fallback failed",
                    mode=selected_mode,
                    original_reason=reason,
                    error=safe_error_text(exc),
                )
                return None
            finally:
                try:
                    await fallback.shutdown()
                except Exception as exc:
                    logger.debug(
                        "fallback OKX executor shutdown failed",
                        mode=selected_mode,
                        error=safe_error_text(exc),
                    )

        executor = (
            getattr(self, "_okx_live", None)
            if selected_mode == "live"
            else getattr(self, "_okx_paper", None)
        )
        fresh_cached = self._cached_okx_balance_snapshot(
            selected_mode,
            max_age_seconds=OKX_BALANCE_SNAPSHOT_FRESH_SECONDS,
        )
        if fresh_cached:
            return fresh_cached
        lock = self._okx_balance_snapshot_lock_for_mode(selected_mode)
        if lock.locked():
            refresh_cached = cached_snapshot("OKX balance refresh already in progress")
            if refresh_cached:
                return refresh_cached
            # Concurrent entry candidates must share the in-flight refresh
            # result.  Returning ``None`` here made every candidate after the
            # first one fail as ``account_incomplete`` even though the account
            # request itself succeeded a moment later.
            try:
                await asyncio.wait_for(
                    lock.acquire(),
                    timeout=OKX_BALANCE_SNAPSHOT_CONTENTION_WAIT_SECONDS,
                )
            except TimeoutError:
                logger.warning(
                    "OKX balance refresh contention exceeded wait budget",
                    mode=selected_mode,
                    wait_seconds=OKX_BALANCE_SNAPSHOT_CONTENTION_WAIT_SECONDS,
                )
                return cached_snapshot("OKX balance refresh contention timeout")
            else:
                try:
                    joined_cached = self._cached_okx_balance_snapshot(
                        selected_mode,
                        max_age_seconds=OKX_BALANCE_SNAPSHOT_STALE_SECONDS,
                    )
                    if joined_cached:
                        return joined_cached
                finally:
                    lock.release()
                return cached_snapshot("OKX balance refresh completed without a usable snapshot")
        stale_cached = cached_snapshot("OKX balance snapshot refresh scheduled")
        if stale_cached and allow_stale_while_refresh:
            self._schedule_okx_balance_snapshot_refresh(selected_mode)
            stale_cached["refresh_in_background"] = True
            return stale_cached
        async with lock:
            fresh_cached = self._cached_okx_balance_snapshot(
                selected_mode,
                max_age_seconds=OKX_BALANCE_SNAPSHOT_FRESH_SECONDS,
            )
            if fresh_cached:
                return fresh_cached
            try:
                if not executor:
                    executor = await self._get_okx_executor_for_mode(selected_mode)
            except Exception as exc:
                reason = f"executor unavailable: {safe_error_text(exc)}"
                fallback_snapshot = cached_snapshot(reason) or await fresh_executor_snapshot(reason)
                if fallback_snapshot:
                    return fallback_snapshot
                return None
            try:
                snapshot = await self._fetch_okx_balance_snapshot_with_transient_retry(
                    executor,
                    selected_mode,
                    timeout_seconds=8.0,
                )
                remembered = self._remember_okx_balance_snapshot_for_mode(selected_mode, snapshot)
                if remembered is None:
                    reason = (
                        safe_error_text(
                            snapshot.get("error")
                            if isinstance(snapshot, dict)
                            else "empty snapshot"
                        )
                        or "OKX balance snapshot is empty"
                    )
                    fallback_snapshot = cached_snapshot(reason) or await fresh_executor_snapshot(
                        reason
                    )
                    if fallback_snapshot:
                        return fallback_snapshot
                    return None
                return remembered
            except TimeoutError:
                logger.warning("timed out fetching OKX balance snapshot", mode=selected_mode)
                reason = "OKX balance snapshot request timed out"
                fallback_snapshot = cached_snapshot(reason) or await fresh_executor_snapshot(reason)
                if fallback_snapshot:
                    return fallback_snapshot
                return None
            except Exception as exc:
                logger.warning(
                    "failed to fetch OKX balance snapshot",
                    mode=selected_mode,
                    error=safe_error_text(exc),
                )
                reason = safe_error_text(exc)
                fallback_snapshot = cached_snapshot(reason) or await fresh_executor_snapshot(reason)
                if fallback_snapshot:
                    return fallback_snapshot
                return None

    async def _fetch_okx_balance_snapshot_with_transient_retry(
        self,
        executor: Any,
        mode: str,
        *,
        timeout_seconds: float,
    ) -> dict[str, Any] | None:
        """Read one OKX balance snapshot, retrying only fast temporary errors.

        One attempt made every read fail closed whenever OKX answered 50001,
        even though a verified snapshot was available moments later.  The
        retry is bounded and re-reads the exchange; it never reuses an
        unverified snapshot.
        """

        snapshot: dict[str, Any] | None = None
        for attempt in range(1, OKX_BALANCE_TRANSIENT_RETRY_ATTEMPTS + 1):
            snapshot = await asyncio.wait_for(
                executor.get_balance_snapshot("USDT"),
                timeout=timeout_seconds,
            )
            if self._remember_okx_balance_snapshot_for_mode(mode, snapshot) is not None:
                return snapshot
            error = snapshot.get("error") if isinstance(snapshot, dict) else None
            if (
                attempt >= OKX_BALANCE_TRANSIENT_RETRY_ATTEMPTS
                or not is_okx_temporary_service_error(error)
            ):
                return snapshot
            logger.info(
                "OKX balance temporary service error, retrying balance read",
                mode=mode,
                attempt=attempt,
            )
            await asyncio.sleep(OKX_BALANCE_TRANSIENT_RETRY_DELAY_SECONDS)
        return snapshot

    def _schedule_okx_balance_snapshot_refresh(self, mode: str) -> None:
        selected_mode = "live" if mode == "live" else "paper"
        tasks = getattr(self, "_okx_balance_snapshot_refresh_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._okx_balance_snapshot_refresh_tasks = tasks
        current = tasks.get(selected_mode)
        if current is not None and not current.done():
            return
        tasks[selected_mode] = asyncio.create_task(
            self._refresh_okx_balance_snapshot_for_mode(selected_mode)
        )

    async def _refresh_okx_balance_snapshot_for_mode(self, mode: str) -> None:
        try:
            await self._get_okx_balance_snapshot_for_mode(
                mode,
                allow_stale_while_refresh=False,
            )
        except Exception as exc:
            logger.warning(
                "background OKX balance snapshot refresh failed",
                mode=mode,
                error=safe_error_text(exc),
            )
        finally:
            tasks = getattr(self, "_okx_balance_snapshot_refresh_tasks", None)
            if isinstance(tasks, dict):
                task = asyncio.current_task()
                if tasks.get(mode) is task:
                    tasks.pop(mode, None)

    async def _sync_paper_after_okx(
        self,
        model_name: str,
        decision: DecisionOutput,
        result: ExecutionResult,
    ) -> None:
        """Do not mirror OKX executions into PaperExecutor memory in Phase 3."""

        return

    async def _on_mode_changed(self, manager) -> None:
        """Reinitialize all LLM agent instances when trading mode changes."""
        for model in self.models.get_all():
            if hasattr(model, "reinitialize"):
                try:
                    await model.reinitialize()
                    logger.info(
                        "model reinitialized for new mode", name=model.name, mode=manager.mode.value
                    )
                except Exception as e:
                    logger.error(
                        "failed to reinit model on mode change",
                        name=model.name,
                        error=safe_error_text(e),
                    )

    def _decision_side(self, decision: DecisionOutput) -> str:
        return self.execution_result_factory.decision_side(decision)

    def _action_label_text(self, action: Action | str | None) -> str:
        return self.execution_result_factory.action_label(action)

    def _safe_float(self, value: Any, default: float = 0.0) -> float:
        try:
            if value is None:
                return default
            return float(value)
        except (TypeError, ValueError):
            return default

    def _safe_int(self, value: Any, default: int = 0) -> int:
        try:
            if value is None:
                return default
            return int(float(value))
        except (TypeError, ValueError):
            return default

    def _safe_dict(self, value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    def _safe_list(self, value: Any) -> list[Any]:
        return value if isinstance(value, list) else []

    def _price_from_feature_like(self, value: Any) -> float:
        """Extract a usable current price from feature/ticker-like payloads."""

        if value is None:
            return 0.0
        if isinstance(value, dict):
            candidates = (
                value.get("current_price"),
                value.get("last_price"),
                value.get("last"),
                value.get("close"),
                value.get("price"),
            )
        else:
            candidates = (
                getattr(value, "current_price", None),
                getattr(value, "last_price", None),
                getattr(value, "last", None),
                getattr(value, "close", None),
                getattr(value, "price", None),
            )
        for candidate in candidates:
            price = self._safe_float(candidate, 0.0)
            if price > 0:
                return price
        return 0.0

    def _attach_decision_timing(
        self,
        decision: DecisionOutput | None,
        started_at: datetime,
        stage: str,
    ) -> None:
        if not isinstance(decision, DecisionOutput):
            return
        completed_at = datetime.now(UTC)
        raw = self._safe_dict(decision.raw_response)
        raw["timing"] = {
            **self._safe_dict(raw.get("timing")),
            "stage": stage,
            "analysis_started_at": started_at.isoformat(),
            "decision_completed_at": completed_at.isoformat(),
            "analysis_duration_sec": round((completed_at - started_at).total_seconds(), 3),
        }
        decision.raw_response = raw

    async def _latest_price_for_symbol(self, symbol: str) -> float:
        normalized = self._normalize_position_symbol(symbol) or symbol
        candidates = [symbol, normalized]
        try:
            latest_tickers = getattr(self.data_service.ws_client, "latest_tickers", {}) or {}
            for key in candidates:
                price = self._price_from_feature_like(latest_tickers.get(key))
                if price > 0:
                    return price
        except Exception as exc:
            logger.debug(
                "failed to read latest price from market cache",
                symbol=symbol,
                error=safe_error_text(exc),
            )

        try:
            raw_ticker = await self.data_service.rest_client.fetch_ticker(normalized)
            price = self._price_from_feature_like(raw_ticker)
            if price > 0:
                return price
        except Exception as e:
            logger.warning(
                "pre-order latest price fetch failed",
                symbol=symbol,
                error=safe_error_text(e),
            )

        try:
            fresh = await asyncio.wait_for(
                self._get_feature_vector_snapshot(
                    normalized,
                    wait_for_sentiment=False,
                    block_on_remote_indicators=False,
                    block_on_remote_derivatives=False,
                ),
                timeout=ENTRY_PRICE_RECHECK_TIMEOUT_SECONDS,
            )
            price = self._price_from_feature_like(fresh)
            if price > 0:
                logger.warning(
                    "pre-order latest price recovered from feature snapshot",
                    symbol=symbol,
                    price=price,
                )
                return price
        except Exception as exc:
            logger.warning(
                "pre-order latest price feature fallback failed",
                symbol=symbol,
                error=safe_error_text(exc),
            )
        return 0.0

    def _short_text(self, value: Any, limit: int = 180) -> str:
        return " ".join(str(value or "").split())[:limit]

    def _rejected_execution_result(
        self, decision: DecisionOutput, error: Exception | str
    ) -> ExecutionResult:
        return self.execution_result_factory.rejected(decision, error)

    async def _log_decision(self, decision: DecisionOutput, is_paper: bool) -> int | None:
        self._attach_analysis_idempotency(decision, is_paper=is_paper)
        if is_paper:
            raw = self._safe_dict(decision.raw_response)
            attach_initial_trade_recommendation(
                decision,
                analysis_type=self.decision_persistence.analysis_type(decision, raw),
                execution_mode="paper",
            )
        decision_id = await self.decision_persistence.log_decision(decision, is_paper)
        if decision_id is not None:
            await self._record_strategy_learning_event(
                mode="paper" if is_paper else "live",
                model_name=decision.model_name or ENSEMBLE_TRADER_NAME,
                symbol=decision.symbol,
                decision=decision,
                event_type="decision_logged",
                event_status="recorded",
                reason=decision.reasoning,
                decision_id=decision_id,
                attribution={
                    "source": "ai_decision",
                    "analysis_type": self._safe_dict(decision.raw_response).get("analysis_type"),
                },
            )
        return decision_id

    def _attach_analysis_idempotency(self, decision: DecisionOutput, *, is_paper: bool) -> None:
        round_id = _analysis_round_id_context.get()
        if not round_id:
            return
        raw = self._safe_dict(decision.raw_response)
        analysis_type = self.decision_persistence.analysis_type(decision, raw)
        snapshot = self._safe_dict(decision.feature_snapshot)
        timeframe = str(
            snapshot.get("technical_indicator_timeframe")
            or snapshot.get("sequence_timeframe")
            or snapshot.get("short_returns_timeframe")
            or "mixed"
        )
        components = {
            "round_id": round_id,
            "symbol": self._normalize_position_symbol(decision.symbol) or decision.symbol,
            "timeframe": timeframe,
            "analysis_type": analysis_type,
        }
        key_version = "analysis-v1"
        if analysis_type == "position":
            key_version = "analysis-v2"
            # A position group's phase is stable even if its feature snapshot changes.
            del components["timeframe"]
            components["model_name"] = decision.model_name
            components["execution_mode"] = "paper" if is_paper else "live"
            if decision.is_exit and raw.get("fast_risk_trigger"):
                components["phase"] = "fast_risk_exit"
                components["side"] = "long" if decision.action == Action.CLOSE_LONG else "short"
            elif raw.get("position_fast_scan"):
                components["phase"] = "fast_scan_observation"
            else:
                components["phase"] = "position_review"
        digest = hashlib.sha256(
            json.dumps(components, ensure_ascii=True, sort_keys=True).encode("utf-8")
        ).hexdigest()
        raw["analysis_idempotency"] = components
        raw["analysis_idempotency_key"] = f"{key_version}:{digest}"
        decision.raw_response = raw

    def _json_safe_payload(self, value: Any) -> Any:
        """Return a JSON-column-safe copy of model/feature payloads."""
        return self.decision_persistence.json_safe_payload(value)

    def _side_label(self, side: str) -> str:
        return (
            "做多"
            if str(side).lower() == "long"
            else "做空"
            if str(side).lower() == "short"
            else str(side)
        )

    async def _log_trade(
        self,
        result,
        model_name: str,
        decision: DecisionOutput,
        decision_id: int | None = None,
    ) -> None:
        await self.trade_order_log_service.log_trade(
            result,
            model_name,
            decision,
            decision_id,
        )

    async def _persist_position_from_execution(
        self,
        model_name: str,
        decision: DecisionOutput,
        result,
        execution_mode: str,
    ) -> None:
        async with self._exchange_reconcile_lock:
            await self.position_execution_persistence.persist(
                model_name=model_name,
                decision=decision,
                result=result,
                execution_mode=execution_mode,
            )

    async def _log_risk_event(
        self,
        event_type: str,
        symbol: str,
        details: str,
        model_name: str,
        severity: str = "warn",
    ) -> None:
        try:
            details = str(sanitize_text(details) or details or "")
            async with get_session_ctx() as session:
                repo = RiskRepository(session)
                await repo.log_risk_event(
                    {
                        "event_type": event_type,
                        "severity": severity,
                        "symbol": symbol,
                        "details": {"message": details},
                        "triggered_by_model": model_name,
                    }
                )
        except Exception as exc:
            logger.debug(
                "failed to log risk event",
                event_type=event_type,
                symbol=symbol,
                error=safe_error_text(exc),
            )

    async def _mark_decision_executed(self, decision_id: int, execution_price: float) -> None:
        await self.decision_persistence.mark_executed(decision_id, execution_price)

    def _execution_reason_is_unusable(self, reason: Any) -> bool:
        return self.decision_persistence.execution_reason_is_unusable(reason)

    def _recover_execution_reason_from_decision_row(
        self,
        decision: AIDecision | None,
        fallback: Any = None,
    ) -> str | None:
        return self.decision_reason_recovery.recover(decision, fallback)

    def _record_decision_stage(
        self,
        decision: DecisionOutput,
        stage: str,
        status: str,
        reason: str | None,
        data: dict[str, Any] | None = None,
        *,
        duration_sec: float | None = None,
    ) -> dict[str, Any]:
        return self.decision_persistence.record_stage(
            decision,
            stage,
            status,
            reason,
            data,
            duration_sec=duration_sec,
        )

    async def _record_and_persist_decision_stage(
        self,
        decision_id: int | None,
        decision: DecisionOutput,
        stage: str,
        status: str,
        reason: str | None,
        data: dict[str, Any] | None = None,
        duration_sec: float | None = None,
    ) -> dict[str, Any]:
        return await self.decision_persistence.record_and_persist_stage(
            decision_id=decision_id,
            decision=decision,
            stage=stage,
            status=status,
            reason=reason,
            data=data,
            duration_sec=duration_sec,
        )

    async def _record_decision_reason_strategy_event(
        self,
        decision_id: int,
        reason: str | None,
    ) -> None:
        try:
            async with get_session_ctx() as session:
                row = await session.get(AIDecision, int(decision_id))
                if row is None:
                    return
                raw = self._safe_dict(row.raw_llm_response)
                strategy_context = self._safe_dict(raw.get("strategy_learning_context"))
                text = str(reason or "")
                lower = text.lower()
                status = "skipped"
                severity = "info"
                event_type = "decision_reason"
                if any(
                    token in lower
                    for token in ("reject", "rejected", "拒绝", "拦截", "block", "blocked")
                ):
                    status = "blocked"
                    severity = "warn"
                    event_type = "decision_blocked"
                if any(
                    token in lower for token in ("expert_integrity", "fallback", "partial_batch")
                ):
                    event_type = "expert_fallback"
                    severity = "warn"
                if any(
                    token in lower for token in ("capacity", "max_position", "仓位", "满仓", "限制")
                ):
                    event_type = "capacity_block"
                    severity = "warn"
                if any(
                    token in lower
                    for token in ("error", "failed", "异常", "失败", "timeout", "超时")
                ):
                    status = "failed"
                    severity = "error"
                await self._record_strategy_learning_event(
                    mode="paper" if bool(row.is_paper) else "live",
                    model_name=row.model_name or ENSEMBLE_TRADER_NAME,
                    symbol=row.symbol,
                    action=row.action,
                    event_type=event_type,
                    event_status=status,
                    reason=text,
                    severity=severity,
                    decision_id=decision_id,
                    strategy_context=strategy_context,
                    raw_response=raw,
                    attribution={"source": "decision_reason", "execution_reason": text},
                )
        except Exception as exc:
            logger.debug(
                "failed to record strategy decision reason event",
                decision_id=decision_id,
                error=safe_error_text(exc),
            )

    async def _mark_decision_reason(self, decision_id: int, reason: str | None) -> None:
        await self.decision_persistence.mark_reason(
            decision_id,
            reason,
            reason_recoverer=self._recover_execution_reason_from_decision_row,
        )
        await self._record_decision_reason_strategy_event(decision_id, reason)

    async def _mark_decision_pending_execution(self, decision_id: int, reason: str) -> None:
        """Mark an entry as in-flight without letting final-round fallback overwrite it."""
        await self.decision_persistence.mark_pending_execution(decision_id, reason)

    async def _duplicate_decision_order_reason(
        self,
        decision_id: int,
        decision: DecisionOutput,
    ) -> str | None:
        """Prevent the same decision row from submitting more than one OKX order."""
        return await self.decision_persistence.duplicate_order_reason(decision_id, decision)

    async def _mark_decision_raw_response(
        self, decision_id: int, raw_response: dict | None
    ) -> None:
        await self.decision_persistence.update_raw_response(decision_id, raw_response)

    async def _fill_missing_decision_reasons(
        self,
        decision_ids: set[int] | list[int],
        reason: str,
    ) -> None:
        await self.decision_persistence.fill_missing_reasons(decision_ids, reason)

    async def _finalize_round_unresolved_decisions(
        self,
        decision_ids: set[int] | list[int],
        decisions: dict[int, DecisionOutput],
        reason: str,
    ) -> None:
        executable_decisions = self._round_unresolved_executable_decisions(decisions)
        if not executable_decisions:
            return
        await self._finalize_unresolved_decision_states(executable_decisions, reason)

    @staticmethod
    def _round_unresolved_executable_decisions(
        decisions: dict[int, DecisionOutput],
    ) -> dict[int, DecisionOutput]:
        """Only executable actions need a round-end terminal state.

        Hold decisions and fast-prefilter observations are already terminal from
        a trading perspective.  Finalizing them as "did not enter order flow"
        pollutes dashboard reasons and teaches strategy learning that passive
        observations were failed entry candidates.
        """

        return {
            int(decision_id): decision
            for decision_id, decision in decisions.items()
            if decision_id
            and (decision.is_entry or decision.is_exit)
            and not TradingService._decision_has_terminal_state(decision)
        }

    @staticmethod
    def _decision_has_terminal_state(decision: DecisionOutput) -> bool:
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        summary = decision_state_from_raw(raw).get("summary")
        if not isinstance(summary, dict):
            return False
        return is_decision_terminal_state(
            summary.get("final_stage"),
            summary.get("final_status"),
        )

    async def _finalize_unresolved_decision_states(
        self,
        decisions: dict[int, DecisionOutput],
        reason: str,
    ) -> None:
        await self.decision_persistence.finalize_unresolved_decisions(decisions, reason)

    def _execution_reason_from_result(self, result: ExecutionResult | None) -> str:
        return self.execution_result_classifier.reason_from_result(result)

    def _translate_execution_error_text(self, text: str | None) -> str | None:
        return self.execution_result_classifier.translate_execution_error_text(text)

    def _is_exit_tracking_execution(self, result: ExecutionResult | None) -> bool:
        return self.execution_result_classifier.is_exit_tracking_execution(result)

    def _is_exit_progress_execution(self, result: ExecutionResult | None) -> bool:
        return self.execution_result_classifier.is_exit_progress_execution(result)

    def _is_exchange_confirmed_execution(self, result: ExecutionResult | None) -> bool:
        """Only treat an execution as real after OKX returns a concrete order id."""

        return self.execution_result_classifier.is_exchange_confirmed_execution(result)

    async def _mark_decision_outcome(self, decision_id: int, outcome: str, pnl_pct: float) -> None:
        await self.decision_persistence.mark_outcome(decision_id, outcome, pnl_pct)

    async def _publish_dashboard_update(self, results: dict) -> None:
        """Publish a dashboard update via Redis pub/sub."""
        if self.redis:
            try:
                import json

                await self.redis.publish(
                    "dashboard:update",
                    json.dumps(
                        {
                            "type": "trading_round",
                            "timestamp": datetime.now(UTC).isoformat(),
                            "mode": mode_manager.mode.value,
                            "decisions": results.get("decisions", []),
                            "executions": results.get("executions", []),
                            "stats": self.get_stats(),
                        },
                        default=str,
                    ),
                )
            except Exception as exc:
                logger.debug("dashboard redis publish failed", error=safe_error_text(exc))

    async def record_equity_snapshot(self) -> None:
        """Record OKX account equity for the in-memory PnL chart."""
        now = datetime.now(UTC).isoformat()
        active_names = {ENSEMBLE_TRADER_NAME}
        # Remove stale data from deleted models
        for stale in list(self._pnl_history.keys()):
            if stale not in active_names:
                del self._pnl_history[stale]
        for model_name in active_names:
            snapshot = await self._get_okx_balance_snapshot_for_mode(mode_manager.mode.value)
            equity = balance_from_snapshot(snapshot)
            if equity <= 0:
                logger.warning(
                    "skip equity snapshot because OKX equity is unavailable",
                    model=model_name,
                    mode=mode_manager.mode.value,
                )
                continue
            self._pnl_history.setdefault(model_name, []).append(
                {
                    "time": now,
                    "equity": round(equity, 2),
                }
            )
            # Keep last 500 snapshots per model
            if len(self._pnl_history[model_name]) > 500:
                self._pnl_history[model_name] = self._pnl_history[model_name][-500:]

    def get_pnl_history(self) -> dict[str, list[dict]]:
        """Return PnL equity history only for currently active models."""
        active_names = {ENSEMBLE_TRADER_NAME}
        return {
            name: snapshots for name, snapshots in self._pnl_history.items() if name in active_names
        }

    def get_stats(self, mode_filter: str | None = None) -> dict[str, Any]:
        settings.refresh_runtime_env()
        uptime = (datetime.now(UTC) - self._start_time).total_seconds() if self._start_time else 0
        now = datetime.now(UTC)
        market_state = self._runtime_state("market")
        position_state = self._runtime_state("position")
        active_scoped_states = [state for state in (market_state, position_state) if state.active]
        round_active = bool(active_scoped_states) or (
            self._last_round_started_at is not None
            and (
                self._last_round_finished_at is None
                or self._last_round_finished_at < self._last_round_started_at
            )
        )
        current_state = (
            max(
                active_scoped_states,
                key=lambda state: state.last_started_at or datetime.min.replace(tzinfo=UTC),
            )
            if active_scoped_states
            else self._runtime_state(_analysis_scope_context.get())
        )
        round_running_seconds = (
            int((now - current_state.last_started_at).total_seconds())
            if current_state.active and current_state.last_started_at
            else 0
        )
        stage_labels = {
            "idle": "\u7a7a\u95f2\uff0c\u7b49\u5f85\u4e0b\u4e00\u8f6e\u5206\u6790",
            "starting": "\u51c6\u5907\u5f00\u59cb\u672c\u8f6e\u5206\u6790",
            "shadow_backtests": "\u66f4\u65b0\u5f71\u5b50\u590d\u76d8",
            "stale_entry_maintenance": "\u6e05\u7406\u8fc7\u671f\u5f00\u4ed3\u5019\u9009",
            "sync_exchange_positions": "\u540c\u6b65 OKX \u4ed3\u4f4d/\u4fdd\u62a4\u5355",
            "load_open_positions": "\u8bfb\u53d6\u672c\u5730\u6301\u4ed3",
            "recover_pending_exits": "\u8865\u6267\u884c\u672a\u5b8c\u6210\u5e73\u4ed3",
            "new_pair_pause_check": "\u68c0\u67e5\u65b0\u5f00\u4ed3\u6682\u505c\u72b6\u6001",
            "record_new_pair_pause_state": "\u8bb0\u5f55\u65b0\u5f00\u4ed3\u6682\u505c\u72b6\u6001",
            "select_symbols": "\u7b5b\u9009\u672c\u8f6e\u5206\u6790\u5e01\u79cd",
            "fetch_features": "\u83b7\u53d6\u884c\u60c5\u6307\u6807",
            "refresh_position_prices": "\u5237\u65b0\u6301\u4ed3\u4ef7\u683c",
            "enforce_sl_tp": "\u68c0\u67e5\u6b62\u76c8\u6b62\u635f",
            "review_open_positions": "\u590d\u76d8\u5f53\u524d\u6301\u4ed3",
            "publish_results": "\u5199\u5165\u5e76\u63a8\u9001\u5206\u6790\u7ed3\u679c",
            "error": "\u672c\u8f6e\u5f02\u5e38",
        }
        stage_label = stage_labels.get(current_state.current_stage)
        if stage_label is None and current_state.current_stage.startswith("analyze:"):
            stage_label = f"\u6b63\u5728\u5206\u6790 {current_state.current_stage.split(':', 1)[1]}"
        elif stage_label is None and current_state.current_stage.startswith("execute:"):
            stage_label = f"\u6b63\u5728\u6267\u884c {current_state.current_stage.split(':', 1)[1]} \u8ba2\u5355"
        elif stage_label is None:
            stage_label = current_state.current_stage

        # Filter decisions/execs by mode if requested
        is_paper_filter = None if mode_filter is None else (mode_filter == "paper")
        if is_paper_filter is not None:
            recent_decs = [
                d for d in self._recent_decisions if d.get("is_paper", True) == is_paper_filter
            ]
            recent_execs = [
                e for e in self._recent_executions if e.get("is_paper", True) == is_paper_filter
            ]
        else:
            recent_decs = self._recent_decisions
            recent_execs = self._recent_executions

        stats = {
            "running": self._running,
            "mode": mode_manager.mode.value,
            "paused": mode_manager.is_paused,
            "entry_paused": bool(
                mode_manager.is_paused
                or self._safe_dict(getattr(self, "_entry_pause_reasons", {})).get(
                    ENSEMBLE_TRADER_NAME
                )
            ),
            "entry_pause_reason": self._safe_dict(getattr(self, "_entry_pause_reasons", {})).get(
                ENSEMBLE_TRADER_NAME
            )
            or (
                "当前执行账户已暂停投资：停止新开仓和新订单提交。"
                if mode_manager.is_paused
                else None
            ),
            "market_analysis_paused": bool(
                self._safe_dict(getattr(self, "_new_pair_pause_reasons", {})).get(
                    ENSEMBLE_TRADER_NAME
                )
            ),
            "market_analysis_pause_reason": self._safe_dict(
                getattr(self, "_new_pair_pause_reasons", {})
            ).get(ENSEMBLE_TRADER_NAME),
            "uptime_seconds": int(uptime),
            "started_at": self._start_time.isoformat() if self._start_time else None,
            "heartbeat_at": now.isoformat(),
            "last_heartbeat_at": now.isoformat(),
            "decisions_total": self._decision_count,
            "trades_total": self._trade_count,
            "recent_decisions": recent_decs,
            "recent_executions": recent_execs,
            "market_entry_pipeline": self._market_entry_pipeline_snapshot(),
            "current_stage": current_state.current_stage,
            "current_stage_label": stage_label,
            "round_active": round_active,
            "round_running_seconds": round_running_seconds,
            "market_analysis_watchdog_seconds": int(self.market_round_watchdog_seconds()),
            "position_analysis_watchdog_seconds": int(self.position_round_watchdog_seconds()),
            "market_current_stage": market_state.current_stage,
            "market_round_active": market_state.active,
            "market_last_error": market_state.last_error,
            "position_current_stage": position_state.current_stage,
            "position_round_active": position_state.active,
            "position_last_error": position_state.last_error,
            "market_stage_durations": self._recent_stage_durations(market_state),
            "position_stage_durations": self._recent_stage_durations(position_state),
            "last_position_price_refresh_diagnostics": self._safe_dict(
                getattr(self, "_last_position_price_refresh_diagnostics", {})
            ),
            "last_round_started_at": (
                self._last_round_started_at.isoformat() if self._last_round_started_at else None
            ),
            "last_round_finished_at": (
                self._last_round_finished_at.isoformat() if self._last_round_finished_at else None
            ),
            "last_market_round_started_at": (
                market_state.last_started_at.isoformat() if market_state.last_started_at else None
            ),
            "last_market_round_finished_at": (
                market_state.last_finished_at.isoformat() if market_state.last_finished_at else None
            ),
            "last_position_round_started_at": (
                position_state.last_started_at.isoformat()
                if position_state.last_started_at
                else None
            ),
            "last_position_round_finished_at": (
                position_state.last_finished_at.isoformat()
                if position_state.last_finished_at
                else None
            ),
            "last_round_error": (
                market_state.last_error or position_state.last_error or self._last_round_error
            ),
            "last_market_candidate_funnel": self._safe_dict(
                getattr(self, "_last_market_candidate_funnel", {})
            ),
            "last_market_round_summary": self._safe_dict(
                getattr(self, "_last_market_round_summary", {})
            ),
            "market_analysis_deferred": self._market_defer_snapshot(),
            "active_model": ENSEMBLE_TRADER_NAME,
            "models": [ENSEMBLE_TRADER_NAME],
            "risk": self.risk_engine.circuit_breaker.get_state(),
            "decision_interval": settings.decision_interval_seconds,
            "market_loop_interval_seconds": round(self.market_loop_interval_seconds(), 3),
            "position_loop_interval_seconds": round(self.position_loop_interval_seconds(), 3),
            "market_round_time_budget_seconds": round(self.market_round_time_budget_seconds(), 3),
            "okx_authoritative_sync": self._okx_authoritative_sync_status_payload(now),
            "shadow_backtest_maintenance": self._shadow_backtest_maintenance_status(),
            "stale_entry_maintenance": self._stale_entry_candidate_maintenance_status(),
        }
        self._write_runtime_heartbeat()
        return stats
