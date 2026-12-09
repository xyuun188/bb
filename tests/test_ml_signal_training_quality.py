from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from config.settings import settings
from core.market_facts import MARKET_FACT_SCHEMA_VERSION
from core.model_artifact_safety import dump_trusted_joblib
from core.training_contracts import (
    SHADOW_LABEL_HORIZONS_MINUTES,
    SHADOW_LABEL_VERSION,
    build_shadow_label_contract,
    compact_shadow_label_contract,
)
from core.training_feature_snapshot import TRAINING_FEATURE_SNAPSHOT_VERSION
from db.repositories.memory_repo import MemoryRepository
from db.session import close_db, get_session_ctx, init_db
from models.learning import ShadowBacktest
from scripts import evaluate_ml_training_windows as ml_window_eval
from scripts import train_ml_signal_model as train_ml_signal_script
from services import ml_signal_service as ml_signal_module
from services import ml_training_dataset
from services.artifact_retirement_audit import (
    PHASE3_ARTIFACT_POLICY_ID,
    PHASE3_REQUIRED_PROMOTION_FLOW,
)
from services.ml_prediction_contract import PREDICTION_SCORE_POLICY_VERSION
from services.ml_readiness import build_ml_readiness_report
from services.ml_signal_service import (
    FEATURE_CONTRACT_VERSION,
    FEATURE_KEYS,
    MULTITASK_PREDICTION_CONTRACT_VERSION,
    MLSignalService,
    _champion_comparison_inputs,
    _configure_single_row_inference,
    _leave_one_symbol_out_stability,
    _training_data_sha256,
    build_training_frame,
    decision_group_partition,
    persist_cached_training_candidate,
    shadow_training_quality_report,
    train_from_frame,
    train_from_frame_with_resource_recovery,
)
from services.ml_training_dataset import (
    count_shadow_training_rows,
    load_authoritative_trade_training_samples,
    load_shadow_training_rows,
    select_shadow_training_rows,
)
from services.model_artifact_registry import (
    ARTIFACT_REGISTRY_VERSION,
    ModelArtifactRegistry,
    ResolvedModelArtifact,
)
from services.model_training_state import LOCAL_ML_MODEL_IDS, ModelTrainingStateStore
from services.phase3_boundary import PHASE3_CLEAN_START_UTC
from services.profit_supervision import (
    AUTHORITATIVE_REALIZED_RETURN_TASK,
    COUNTERFACTUAL_EXECUTION_COST_TASK,
    PROFIT_SUPERVISION_VERSION,
)
from services.profit_training_contract import PROFIT_TRAINING_TARGET
from services.return_objective import (
    HOLDOUT_REALIZED_RETURN_BASIS,
    HOLDOUT_RETURN_METRIC_CONTRACT_VERSION,
    HOLDOUT_SCORE_BASIS,
    RETURN_LABEL_NAME,
    RETURN_LABEL_VERSION,
    RETURN_OBJECTIVE_NAME,
    RETURN_OBJECTIVE_VERSION,
)
from services.training_data_quality import (
    DATA_QUALITY_VERSION,
    MARKET_FACT_CONTRACT_VERSION,
    quality_report,
)
from services.training_epoch import CURRENT_TRAINING_EPOCH_POLICY
from tests.feature_availability_fixtures import seal_synthetic_feature_availability


def test_local_ml_training_retries_on_latest_window_after_memory_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "label_timestamp": pd.date_range(
                "2026-09-01",
                periods=20,
                freq="min",
                tz="UTC",
            ),
            "decision_group": [f"group-{index}" for index in range(20)],
            "id": list(range(20)),
        }
    )
    calls: list[pd.DataFrame] = []

    def fake_train(value: pd.DataFrame, **_kwargs: object) -> dict[str, object]:
        calls.append(value.copy())
        if len(calls) == 1:
            raise MemoryError()
        return {"trained": True}

    monkeypatch.setattr(ml_signal_module, "train_from_frame", fake_train)

    result = train_from_frame_with_resource_recovery(frame)

    assert result["trained"] is True
    assert len(calls) == 2
    assert len(calls[1]) < len(frame)
    assert calls[1]["label_timestamp"].min() > calls[0]["label_timestamp"].min()
    assert result["resource_recovery"]["policy"] == (
        "latest_chronological_window_after_memory_error"
    )


@pytest.fixture(autouse=True)
def _current_training_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ml_training_dataset,
        "load_training_data_start",
        lambda: PHASE3_CLEAN_START_UTC,
    )
    monkeypatch.setattr(
        ml_signal_module,
        "training_data_scope",
        lambda: {
            "training_policy": CURRENT_TRAINING_EPOCH_POLICY,
            "training_epoch_started_at": PHASE3_CLEAN_START_UTC.isoformat(),
            "training_epoch_reset_id": "test-reset",
            "training_data_started_at": PHASE3_CLEAN_START_UTC.isoformat(),
            "pre_epoch_data_training_allowed": False,
            "historical_migration_status": "absent",
            "approved_sample_counts": {},
            "approved_sample_count_total": 0,
        },
    )


def test_loaded_local_ml_estimators_disable_parallel_single_row_inference() -> None:
    estimator = SimpleNamespace(n_jobs=-1)
    bundle = {"long_regressor": SimpleNamespace(named_steps={"model": estimator})}

    _configure_single_row_inference(bundle)

    assert estimator.n_jobs == 1


def test_local_ml_training_uses_bounded_parallelism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ml_signal_module.os,
        "sched_getaffinity",
        lambda _pid: set(range(16)),
        raising=False,
    )
    classifier = ml_signal_module._make_classifier(pd.Series(([0, 1] * 150), dtype=int))
    regressor = ml_signal_module._make_regressor(pd.Series(np.linspace(-1.0, 1.0, 300)))

    assert ml_signal_module._adaptive_training_worker_count() == 2
    assert classifier.named_steps["model"].n_jobs == 2
    assert regressor.named_steps["model"].n_jobs == 2

    ml_signal_module._configure_single_row_inference(
        {"classifier": classifier, "regressor": regressor}
    )
    assert classifier.named_steps["model"].n_jobs == 1
    assert regressor.named_steps["model"].n_jobs == 1


@pytest.mark.asyncio
async def test_authoritative_training_samples_use_compact_trade_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.train_local_ai_tools_models as training_script

    calls: list[bool] = []

    async def fake_loader(*, compact: bool = False) -> list[dict[str, object]]:
        calls.append(compact)
        return [{"outcome_id": "trade-1"}]

    monkeypatch.setattr(training_script, "_load_trade_samples", fake_loader)
    monkeypatch.setattr(
        ml_training_dataset,
        "annotate_samples",
        lambda samples, _kind: samples,
    )

    samples = await load_authoritative_trade_training_samples()

    assert samples == [{"outcome_id": "trade-1"}]
    assert calls == [True]


def test_local_ml_training_cadence_scales_and_enforces_cooldown() -> None:
    recent = ml_signal_module._local_ml_training_cadence(
        previous_decision_group_count=18_175,
        new_decision_group_count=50,
        seconds_since_training=47 * 60,
        distribution_drift_detected=True,
    )
    mature = ml_signal_module._local_ml_training_cadence(
        previous_decision_group_count=18_175,
        new_decision_group_count=182,
        seconds_since_training=2 * 60 * 60,
        distribution_drift_detected=False,
    )

    assert recent["effective_batch_decision_group_threshold"] == 182
    assert recent["minimum_retraining_interval_elapsed"] is False
    assert recent["batch_due"] is False
    assert recent["drift_due"] is False
    assert mature["batch_due"] is True


def test_default_retraining_thresholds_retrain_on_one_percent_of_history() -> None:
    # Production held 148k decision groups and 561k samples.  A five percent
    # increment required ~7,400 new groups (more than a day of labels), so
    # the scheduled run reported ``not_due`` for most of the day.
    params = ml_signal_module._LOCAL_ML_PARAMS
    assert params.batch_decision_group_growth_fraction == 0.01
    assert params.batch_sample_growth_fraction == 0.01
    assert params.minimum_retraining_interval_seconds == 2 * 60 * 60
    cadence = ml_signal_module._local_ml_training_cadence(
        previous_decision_group_count=148_000,
        new_decision_group_count=1_600,
        seconds_since_training=2 * 60 * 60,
        distribution_drift_detected=False,
    )
    assert cadence["effective_batch_decision_group_threshold"] == 1_480
    assert cadence["batch_due"] is True
    assert cadence["minimum_retraining_interval_elapsed"] is True


def test_walk_forward_report_scopes_primary_horizon_and_keeps_other_horizons_diagnostic() -> None:
    frame = _training_frame(80)
    frame["horizon_minutes"] = [5, 15, 60, 240] * 20

    report = ml_signal_module._walk_forward_return_report(frame)

    primary = ml_signal_module.PRIMARY_PREDICTION_HORIZON_MINUTES
    assert report["primary_horizon_minutes"] == primary
    assert report["primary_horizon_available"] is True
    assert report["version"] == ml_signal_module.WALK_FORWARD_REPORT_VERSION
    assert report["fitted_horizons"] == [primary]
    assert report["source_horizons"] == [5, 15, 60, 240]
    assert report["training_horizon_policy"] == ml_signal_module.TRAINING_HORIZON_POLICY
    assert report["mixed_horizon_fit_allowed"] is False
    assert set(report["unfitted_horizon_diagnostics"]) == {
        str(horizon) for horizon in (5, 15, 60, 240) if horizon != primary
    }
    assert set(report["sides"]) == {"long", "short"}
    assert report["folds"]
    assert report["evaluation_horizon_minutes"] == primary
    assert all(fold["horizon_minutes"] == primary for fold in report["folds"])


def test_primary_horizon_fit_ignores_contradicting_short_horizon_labels() -> None:
    """Short-horizon labels must not leak into the 240-minute fit."""

    primary = ml_signal_module.PRIMARY_PREDICTION_HORIZON_MINUTES
    other = 5 if primary != 5 else 15

    primary_only = _training_frame(80)
    primary_only["horizon_minutes"] = primary

    mixed = primary_only.copy()
    contradictory = primary_only.copy()
    contradictory["horizon_minutes"] = other
    contradictory["long_return_pct"] = -9.0
    contradictory["short_return_pct"] = -8.0
    contradictory["long_win"] = 0
    contradictory["short_win"] = 0
    mixed = pd.concat([mixed, contradictory], ignore_index=True)

    baseline = train_from_frame(primary_only, persist_artifact=False)
    contaminated = train_from_frame(mixed, persist_artifact=False)

    assert baseline["primary_prediction_horizon_minutes"] == primary
    assert contaminated["primary_prediction_horizon_minutes"] == primary
    assert contaminated["fitted_horizons"] == [primary]
    assert contaminated["source_training_horizons"] == sorted({primary, other})
    assert contaminated["unfitted_horizon_minutes"] == [other]
    assert contaminated["mixed_horizon_fit_allowed"] is False
    assert (
        contaminated["holdout_return_metric_contract"]["sample_count"]
        == baseline["holdout_return_metric_contract"]["sample_count"]
    )
    for side in ("long", "short"):
        assert contaminated["metrics"][f"top_{side}_avg_return_pct"] == pytest.approx(
            baseline["metrics"][f"top_{side}_avg_return_pct"]
        )
        assert contaminated["metrics"][f"top_{side}_profit_factor"] == pytest.approx(
            baseline["metrics"][f"top_{side}_profit_factor"]
        )


def test_train_from_empty_frame_fails_with_training_reason() -> None:
    with pytest.raises(
        ValueError,
        match="training_frame_empty: no eligible primary-horizon rows",
    ):
        train_from_frame(pd.DataFrame(), persist_artifact=False)


@pytest.mark.asyncio
async def test_training_preflight_reports_empty_primary_horizon_without_fitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_rows() -> list[object]:
        return []

    async def no_count() -> int:
        return 0

    async def forbidden_trade_load() -> list[dict[str, object]]:
        raise AssertionError("trade outcomes must not be loaded when shadow rows are empty")

    def forbidden_fit(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("empty data must not enter model fitting")

    monkeypatch.setattr(train_ml_signal_script, "load_primary_horizon_training_rows", no_rows)
    monkeypatch.setattr(train_ml_signal_script, "count_shadow_training_rows", no_count)
    monkeypatch.setattr(
        train_ml_signal_script,
        "load_authoritative_trade_training_samples",
        forbidden_trade_load,
    )
    monkeypatch.setattr(train_ml_signal_script, "train_from_frame", forbidden_fit)
    result = await train_ml_signal_script.run_training()

    assert result["metadata"]["training_blocked"] is True
    assert result["metadata"]["training_block_reason"] == "no_eligible_primary_horizon_rows"
    assert result["metadata"]["primary_prediction_horizon_minutes"] == (
        ml_signal_module.PRIMARY_PREDICTION_HORIZON_MINUTES
    )
    assert result["loaded_row_count"] == 0
    assert result["frame_sample_count"] == 0
    assert result["metadata"]["artifact_persisted"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("persist_artifact", [False, True])
async def test_training_preflight_reports_purged_partition_without_fitting(
    monkeypatch: pytest.MonkeyPatch,
    persist_artifact: bool,
) -> None:
    frame = _training_frame(40)
    frame["horizon_minutes"] = ml_signal_module.PRIMARY_PREDICTION_HORIZON_MINUTES
    frame["label_timestamp"] = pd.date_range(
        "2026-11-12T04:00:00Z",
        periods=len(frame),
        freq="min",
    )
    frame["decision_timestamp"] = frame["label_timestamp"] - pd.Timedelta(hours=4)
    rows = [object() for _ in range(len(frame))]

    async def load_rows() -> list[object]:
        return rows

    async def count_rows() -> int:
        return 1000

    async def forbidden_trade_load() -> list[dict[str, object]]:
        raise AssertionError("immature partitions must not load unrelated trade outcomes")

    def forbidden_fit(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("an empty purged training partition must not enter fitting")

    monkeypatch.setattr(
        train_ml_signal_script,
        "okx_training_refresh_gate",
        lambda: {"allowed": True},
    )
    monkeypatch.setattr(train_ml_signal_script, "load_primary_horizon_training_rows", load_rows)
    monkeypatch.setattr(train_ml_signal_script, "build_training_frame", lambda _rows: frame)
    monkeypatch.setattr(
        train_ml_signal_script,
        "shadow_training_quality_report",
        lambda _rows: {"quality_report": {}},
    )
    monkeypatch.setattr(train_ml_signal_script, "count_shadow_training_rows", count_rows)
    monkeypatch.setattr(
        train_ml_signal_script,
        "load_authoritative_trade_training_samples",
        forbidden_trade_load,
    )
    monkeypatch.setattr(train_ml_signal_script, "train_from_frame", forbidden_fit)

    result = await train_ml_signal_script.run_training(
        skip_quarantine=True,
        persist_artifact=persist_artifact,
        confirm_phase3_rebuild=persist_artifact,
    )

    metadata = result["metadata"]
    assert metadata["training_blocked"] is True
    assert metadata["training_block_reason"] == "decision_group_training_partition_immature"
    assert metadata["artifact_persisted"] is False
    assert result["loaded_row_count"] == 40
    assert result["frame_sample_count"] == 40
    assert result["completed_shadow_sample_count"] == 1000
    assert result["authoritative_trade_sample_count"] is None
    partition = metadata["decision_group_partition"]
    assert partition["train_sample_count"] == 0
    assert partition["holdout_sample_count"] == 20
    assert partition["purged_training_sample_count"] == 20


def test_walk_forward_scores_apply_the_same_dispersion_penalty_as_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train = _training_frame(30)
    validation = _training_frame(2)
    models = [
        SimpleNamespace(fit=lambda *_args, **_kwargs: None),
        SimpleNamespace(fit=lambda *_args, **_kwargs: None),
    ]
    market_model, cost_model = models
    monkeypatch.setattr(ml_signal_module, "_make_regressor", lambda _target: models.pop(0))
    monkeypatch.setattr(
        ml_signal_module,
        "_make_classifier",
        lambda _target: SimpleNamespace(fit=lambda *_args, **_kwargs: None),
    )
    monkeypatch.setattr(ml_signal_module, "_positive_proba", lambda *_args: np.array([0.0, 0.0]))

    def distribution(model, _features):
        if model is market_model:
            return {
                "expected": np.array([2.0, 1.0]),
                "lower_quantile": np.array([-1.0, 0.8]),
                "std": np.array([3.0, 0.1]),
            }
        assert model is cost_model
        return {
            "expected": np.array([0.1, 0.1]),
            "upper_quantile": np.array([0.2, 0.2]),
        }

    monkeypatch.setattr(ml_signal_module, "regression_prediction_distribution", distribution)

    scores, _policy = ml_signal_module._walk_forward_side_scores(train, validation, side="long")

    assert scores.tolist() == pytest.approx([-1.1, 0.8])
    assert int(np.argmax(scores)) == 1


def test_holdout_metrics_bind_to_primary_horizon_only() -> None:
    primary = ml_signal_module.PRIMARY_PREDICTION_HORIZON_MINUTES
    other = 5 if primary != 5 else 15
    frame = _training_frame(80)
    frame["horizon_minutes"] = [primary, other] * 40

    metadata = train_from_frame(
        frame,
        completed_sample_count=80,
        trade_samples=[],
        persist_artifact=False,
    )

    primary_key = str(primary)
    assert metadata["primary_prediction_horizon_minutes"] == primary
    assert metadata["primary_holdout_horizon_available"] is True
    assert metadata["fitted_horizons"] == [primary]
    assert metadata["source_training_horizons"] == sorted({primary, other})
    assert metadata["unfitted_horizon_minutes"] == [other]
    assert metadata["holdout_horizon_diagnostics"][primary_key]["sample_count"] < len(frame)
    assert metadata["metrics"] == metadata["holdout_horizon_diagnostics"][primary_key]["metrics"]
    # Unfitted horizons are recorded as excluded instead of contributing
    # mixed-horizon holdout evidence.
    unfitted = metadata["unfitted_horizon_holdout_diagnostics"][str(other)]
    assert unfitted["status"] == "not_fitted"
    assert unfitted["evidence_eligible"] is False


def _with_return_objective(metadata: dict) -> dict:
    metadata = dict(metadata)
    metadata.setdefault("objective_name", RETURN_OBJECTIVE_NAME)
    metadata.setdefault("objective_version", RETURN_OBJECTIVE_VERSION)
    metadata.setdefault("label_name", RETURN_LABEL_NAME)
    metadata.setdefault("label_version", RETURN_LABEL_VERSION)
    metadata.setdefault(
        "training_cost_policy",
        "separated_market_opportunity_and_execution_cost_tasks",
    )
    metadata.setdefault(
        "holdout_return_metric_contract",
        {
            "version": HOLDOUT_RETURN_METRIC_CONTRACT_VERSION,
            "realized_return_basis": HOLDOUT_REALIZED_RETURN_BASIS,
            "score_basis": HOLDOUT_SCORE_BASIS,
            "tail_loss_basis": "net_after_counterfactual_execution_cost",
            "source": "test_artifact_holdout",
            "observation_window": "test_holdout_window",
            "sample_count": int(metadata.get("test_count") or 1),
            "generated_at": "2026-08-16T00:00:00+00:00",
        },
    )
    metadata.setdefault("profit_supervision_version", PROFIT_SUPERVISION_VERSION)
    metadata.setdefault("feature_contract_version", FEATURE_CONTRACT_VERSION)
    metadata.setdefault(
        "multitask_prediction_contract_version",
        MULTITASK_PREDICTION_CONTRACT_VERSION,
    )
    metadata.setdefault(
        "profit_supervision_report",
        {
            "version": PROFIT_SUPERVISION_VERSION,
            "shadow_market_sample_count": int(metadata.get("sample_count") or 1),
            "shadow_counterfactual_cost_sample_count": int(metadata.get("sample_count") or 1),
            "actual_realized_return_sample_count": 2,
        },
    )
    metadata.setdefault(
        "actual_trade_calibration",
        {
            "version": PROFIT_SUPERVISION_VERSION,
            "profiles": {
                f"*|{side}": {
                    "source_authority": "okx_position_history",
                    "symbol": "*",
                    "side": side,
                    PROFIT_TRAINING_TARGET: {
                        "count": 2,
                        "expected": 0.4,
                        "lower_hinge": 0.2,
                    },
                    "slippage_pct": {
                        "count": 2,
                        "expected": 0.02,
                        "upper_hinge": 0.04,
                    },
                }
                for side in ("long", "short")
            },
        },
    )
    metadata.setdefault("legacy_fixed_training_thresholds_enabled", False)
    metadata.setdefault(
        "market_fact_contract",
        {
            "version": MARKET_FACT_CONTRACT_VERSION,
            "status": "clean",
            "violation_count": 0,
            "assertions": {
                "native_instrument_identity_verified": True,
                "same_contract_price_path_verified": True,
                "executable_market_fact_verified": True,
            },
            "provenance": {
                "source": "test_native_market_facts",
                "observation_window": "test_fixture_window",
                "sample_count": int(metadata.get("sample_count") or 1),
                "generated_at": "2026-07-14T00:00:00+00:00",
                "strategy_version": "test.native-market-fact.v1",
                "fallback_reason": "",
                "data_fingerprint": "test-market-fact-fingerprint",
            },
        },
    )
    metadata.setdefault(
        "tail_loss_policy",
        {
            side: {
                "source": "artifact_holdout_fee_after_return_distribution",
                "observation_window": "test_fixture_window",
                "sample_count": int(metadata.get("sample_count") or 1),
                "generated_at": "2026-07-12T00:00:00+00:00",
                "strategy_version": "test.dynamic-tail.v1",
                "fallback_reason": "",
            }
            for side in ("long", "short")
        },
    )
    metadata.setdefault("tail_loss_scale_pct", {"long": 0.18, "short": 0.18})
    metadata.setdefault("training_data_sha256", "a" * 64)
    metadata.setdefault("source_code_sha256", "b" * 64)
    metadata.setdefault(
        "evaluation_group_policy",
        "chronological_disjoint_decision_groups",
    )
    metadata.setdefault("train_decision_group_count", 2)
    metadata.setdefault("test_decision_group_count", 2)
    metadata.setdefault(
        "decision_group_partition",
        {
            "version": ml_signal_module.DECISION_GROUP_PARTITION_VERSION,
            "ready": True,
            "reason": "ready",
            "sample_count": 32,
            "decision_group_count": 4,
            "candidate_training_decision_group_count": 2,
            "purged_training_decision_group_count": 0,
            "purged_training_sample_count": 0,
            "train_sample_count": 16,
            "train_decision_group_count": 2,
            "holdout_sample_count": 16,
            "holdout_decision_group_count": 2,
            "minimum_train_sample_count": 16,
            "minimum_train_decision_group_count": 2,
            "holdout_decision_start": "2026-07-14T02:00:00+00:00",
            "training_label_end": "2026-07-14T01:00:00+00:00",
            "decision_group_overlap_count": 0,
            "chronological_label_disjoint": True,
        },
    )
    metadata.setdefault(
        "governance_report",
        {
            "quality_fingerprint": "test-quality-fingerprint",
            "artifact_quality_fingerprint": "test-quality-fingerprint",
            "artifact_matches_quality": True,
        },
    )
    ready_return_evidence = {
        "count": 4,
        "avg_return_pct": 0.4,
        "return_lcb_pct": 0.2,
        "profit_factor": 4.0,
        "cvar_10_pct": -0.05,
        "max_drawdown_pct": 0.05,
        "promotion_math_ready": True,
    }

    def entry_evidence() -> dict:
        return {
            "version": ml_signal_module.ENTRY_COHORT_VERSION,
            "prediction_score_policy_version": PREDICTION_SCORE_POLICY_VERSION,
            "sides": {side: dict(ready_return_evidence) for side in ("long", "short")},
        }

    metadata.setdefault("entry_return_evaluation", entry_evidence())
    metadata.setdefault(
        "walk_forward_report",
        {
            "version": ml_signal_module.WALK_FORWARD_REPORT_VERSION,
            "status": "complete",
            "decision_group_disjoint": True,
            "chronological_label_disjoint": True,
            "model_refit_per_fold": True,
            "folds": [
                {
                    "fold": 1,
                    "decision_group_overlap_count": 0,
                    "sides": {side: dict(ready_return_evidence) for side in ("long", "short")},
                },
                {
                    "fold": 2,
                    "decision_group_overlap_count": 0,
                    "sides": {side: dict(ready_return_evidence) for side in ("long", "short")},
                },
            ],
            "sides": {
                side: {
                    **dict(ready_return_evidence),
                    "market_regime_stability": {"stable": True},
                }
                for side in ("long", "short")
            },
        },
    )
    metadata.setdefault(
        "leave_one_symbol_out_report",
        {side: {"stable": True, "rows": []} for side in ("long", "short")},
    )
    metadata.setdefault(
        "oos_return_evaluation",
        {side: dict(ready_return_evidence) for side in ("long", "short")},
    )
    metadata.setdefault(
        "authoritative_trade_return_evidence",
        {
            "version": "2026-07-15.authoritative-trade-return-evidence.v1",
            "data_fingerprint": "c" * 64,
            "sides": {side: dict(ready_return_evidence) for side in ("long", "short")},
        },
    )
    metrics = dict(metadata.get("metrics") or {})
    for side in ("long", "short"):
        top_return = float(metrics.get(f"top_{side}_avg_return_pct") or 0.0)
        metrics.setdefault(f"top_{side}_return_lcb_pct", top_return - 0.01)
        metrics.setdefault(f"top_{side}_profit_factor", 1.8 if top_return > 0 else 0.8)
        metrics.setdefault(f"top_{side}_tail_loss_rate", 0.05)
        metrics.setdefault(f"bottom_{side}_tail_loss_rate", 0.10)
    metadata["metrics"] = metrics

    # Primary-horizon isolation contract: only the fitted primary horizon may
    # carry promotion evidence; other source horizons stay diagnostic.
    primary_horizon = ml_signal_module.PRIMARY_PREDICTION_HORIZON_MINUTES
    metadata.setdefault("horizons", [primary_horizon])
    metadata.setdefault("fitted_horizons", [primary_horizon])
    metadata.setdefault("source_training_horizons", [primary_horizon])
    metadata.setdefault(
        "source_horizon_sample_counts",
        {str(primary_horizon): int(metadata.get("sample_count") or 1)},
    )
    metadata.setdefault("unfitted_horizon_minutes", [])
    metadata.setdefault(
        "training_horizon_policy",
        ml_signal_module.TRAINING_HORIZON_POLICY,
    )
    metadata.setdefault("mixed_horizon_fit_allowed", False)
    metadata.setdefault("primary_prediction_horizon_minutes", primary_horizon)
    metadata.setdefault(
        "primary_prediction_horizon_runtime_policy",
        "runtime_predict_primary_from_training_contract",
    )
    metadata.setdefault(
        "holdout_horizon_diagnostics",
        {
            str(primary_horizon): {
                "sample_count": int(metadata.get("test_count") or 1),
                "metrics": dict(metrics),
                "horizon_minutes": primary_horizon,
            }
        },
    )
    metadata.setdefault(
        "unfitted_horizon_holdout_diagnostics",
        {
            str(horizon): {"status": "not_fitted"}
            for horizon in metadata["unfitted_horizon_minutes"]
        },
    )
    metadata.setdefault("primary_holdout_horizon_available", True)
    walk_forward = metadata.setdefault("walk_forward_report", {})
    walk_forward.setdefault("primary_horizon_minutes", primary_horizon)
    walk_forward.setdefault("evaluation_horizon_minutes", primary_horizon)
    walk_forward.setdefault("primary_horizon_available", True)
    walk_forward.setdefault("fitted_horizons", [primary_horizon])
    walk_forward.setdefault("training_horizon_policy", ml_signal_module.TRAINING_HORIZON_POLICY)
    walk_forward.setdefault("mixed_horizon_fit_allowed", False)
    walk_forward.setdefault("entry_return_evaluation", entry_evidence())
    for fold in walk_forward.get("folds", []):
        fold.setdefault("entry_return_evaluation", entry_evidence())
    return metadata


def _clean_training_market_fact_contract(
    result_at: datetime | None = None,
) -> dict[str, object]:
    contract: dict[str, object] = {
        "version": MARKET_FACT_CONTRACT_VERSION,
        "status": "clean",
        "violation_count": 0,
        "violation_reason_codes": "",
        "native_instrument_identity_verified": True,
        "same_contract_price_path_verified": True,
        "executable_market_fact_verified": True,
        "data_fingerprint": "test-shadow-market-facts",
    }
    if result_at is not None:
        contract["result_source_timestamp_ms"] = int(result_at.timestamp() * 1000)
        contract["result_received_at"] = result_at.isoformat()
    return contract


def _clean_training_label_contract(
    row_id: int,
    due_at: datetime,
    *,
    decision_id: int | None = None,
    horizon_minutes: int = 30,
    long_return_pct: float = 0.1,
    short_return_pct: float = -0.1,
    best_action: str = "hold",
    available_at: datetime | None = None,
) -> dict[str, object]:
    market_fact = _clean_training_market_fact_contract(due_at)
    market_fact["result_received_at"] = (available_at or due_at).isoformat()
    return compact_shadow_label_contract(
        build_shadow_label_contract(
            shadow_backtest_id=row_id,
            decision_id=decision_id or row_id + 10_000,
            horizon_minutes=horizon_minutes,
            long_return_pct=long_return_pct,
            short_return_pct=short_return_pct,
            best_action=best_action,
            long_mfe_pct=max(long_return_pct, 0.0),
            long_mae_pct=max(-long_return_pct, 0.0),
            short_mfe_pct=max(short_return_pct, 0.0),
            short_mae_pct=max(-short_return_pct, 0.0),
            long_stop_loss_triggered=False,
            short_stop_loss_triggered=False,
            long_take_profit_triggered=False,
            short_take_profit_triggered=False,
            long_first_touch="none",
            short_first_touch="none",
            market_fact_contract=market_fact,
            cost_facts={"round_trip_fee_pct": 0.08},
            label_timestamp=available_at or due_at,
            scheduled_label_at=due_at,
        )
    )


def _service_with_metadata(metadata: dict) -> MLSignalService:
    service = MLSignalService()
    service._bundle = {"metadata": _with_return_objective(metadata)}
    service._resolved_artifact = SimpleNamespace(
        activation_manifest={
            "activation_stage": "active",
            "readiness_state": "ready",
            "live_ml_ready": True,
            "blocking_reasons": [],
        }
    )
    service._artifact_registry_status = lambda: {  # type: ignore[method-assign]
        "available": True,
        "activation_manifest": service._resolved_artifact.activation_manifest,
    }
    service._ensure_loaded = lambda: None  # type: ignore[method-assign]
    return service


async def _use_temp_db(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    mask_crypto_universe: bool = True,
) -> None:
    if mask_crypto_universe:

        def synthetic_universe() -> tuple:
            return ()

        monkeypatch.setattr(
            ml_training_dataset,
            "crypto_shadow_candidate_filters",
            synthetic_universe,
        )
    await close_db()
    db_path = tmp_path / "ml-signal-training.db"
    monkeypatch.setattr(settings, "database_url", f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await init_db()


@pytest.mark.asyncio
async def test_local_ml_training_counts_only_phase3_clean_shadow_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await _use_temp_db(monkeypatch, tmp_path)
    async with get_session_ctx() as session:
        session.add_all(
            [
                _db_shadow_row(1, PHASE3_CLEAN_START_UTC - timedelta(minutes=5)),
                _db_shadow_row(2, PHASE3_CLEAN_START_UTC + timedelta(minutes=5)),
                _db_shadow_row(
                    3,
                    PHASE3_CLEAN_START_UTC + timedelta(minutes=10),
                    action="long",
                    best_action="long",
                ),
            ]
        )
        await session.flush()

    try:
        selected = await load_shadow_training_rows()
        count = await count_shadow_training_rows()
    finally:
        await close_db()

    assert count == 2
    assert {row.id for row in selected}.issubset({2, 3})
    assert {row.id for row in selected}
    assert 1 not in {row.id for row in selected}


@pytest.mark.asyncio
async def test_local_ml_loader_uses_frozen_asset_class_without_selecting_winners(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await _use_temp_db(monkeypatch, tmp_path, mask_crypto_universe=False)
    monkeypatch.setattr(
        ml_training_dataset,
        "shadow_is_trainable_trade_opportunity",
        lambda _row: True,
    )
    created_at = PHASE3_CLEAN_START_UTC + timedelta(minutes=5)

    def row(row_id: int, symbol: str, category: str | None, outcome: float) -> ShadowBacktest:
        sample = _db_shadow_row(
            row_id,
            created_at,
            long_return_pct=outcome,
            short_return_pct=-outcome,
            asset_category=category,
        )
        sample.symbol = symbol
        return sample

    async with get_session_ctx() as session:
        session.add_all(
            [
                row(101, "BTC/USDT", "1", -4.0),
                row(102, "SOXL/USDT", "3", 4.0),
                row(103, "OLD/USDT", None, 2.0),
            ]
        )
        await session.commit()

    try:
        selected = await load_shadow_training_rows()
        assert [sample.symbol for sample in selected] == ["BTC/USDT"]
        assert await count_shadow_training_rows() == 1
        assert await ml_training_dataset.count_shadow_training_decision_groups() == 1
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_shadow_label_identity_is_idempotent_and_new_version_is_append_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await _use_temp_db(monkeypatch, tmp_path)
    due_at = datetime(2026, 7, 14, 1, 0, tzinfo=UTC)
    payload = {
        "decision_id": 7001,
        "model_name": "ensemble_trader",
        "execution_mode": "paper",
        "symbol": "BTC/USDT",
        "analysis_type": "market",
        "decision_action": "hold",
        "decision_confidence": 0.7,
        "entry_price": 100.0,
        "feature_snapshot": {},
        "raw_llm_response": {},
        "status": "pending",
        "due_at": due_at,
        "horizon_minutes": 30,
    }
    try:
        async with get_session_ctx() as session:
            repo = MemoryRepository(session)
            first = await repo.create_shadow_backtest(dict(payload))
            duplicate = await repo.create_shadow_backtest(dict(payload))
            next_version = await repo.create_shadow_backtest(
                {**payload, "label_version": "future-shadow-label.v2"}
            )

            assert duplicate.id == first.id
            assert duplicate.label_version == SHADOW_LABEL_VERSION
            assert next_version.id != first.id
            assert next_version.label_version == "future-shadow-label.v2"
    finally:
        await close_db()


def _db_shadow_row(
    row_id: int,
    created_at: datetime,
    *,
    action: str = "hold",
    best_action: str = "hold",
    status: str = "completed",
    long_return_pct: float | None = 0.1,
    short_return_pct: float | None = -0.1,
    asset_category: str | None = None,
) -> ShadowBacktest:
    due_at = created_at + timedelta(minutes=30)
    decision_id = row_id + 10_000
    feature_snapshot = {
        "current_price": 100.0,
        "spread_pct": 0.01,
        "round_trip_fee_pct": 0.08,
        "funding_rate": 0.0,
        "funding_interval_minutes": 480.0,
        "training_market_fact_contract": _clean_training_market_fact_contract(due_at),
        "training_label_contract": _clean_training_label_contract(
            row_id,
            due_at,
            decision_id=decision_id,
            horizon_minutes=SHADOW_LABEL_HORIZONS_MINUTES[0],
            long_return_pct=float(long_return_pct or 0.0),
            short_return_pct=float(short_return_pct or 0.0),
            best_action=best_action,
        ),
    }
    if asset_category is not None:
        feature_snapshot["market_fact"] = {
            "schema_version": MARKET_FACT_SCHEMA_VERSION,
            "native_identity": {
                "inst_id": f"TEST{row_id}-USDT-SWAP",
                "inst_type": "SWAP",
                "uly": f"TEST{row_id}-USDT",
                "contract_spec": {"inst_category": asset_category},
            },
        }
    seal_synthetic_feature_availability(feature_snapshot, decision_at=created_at)
    return ShadowBacktest(
        id=row_id,
        decision_id=decision_id,
        label_version=SHADOW_LABEL_VERSION,
        model_name="ensemble",
        execution_mode="paper",
        symbol=f"TEST{row_id}/USDT",
        analysis_type="market",
        decision_action=action,
        decision_confidence=0.7,
        entry_price=100.0,
        feature_snapshot=feature_snapshot,
        status=status,
        due_at=due_at,
        horizon_minutes=SHADOW_LABEL_HORIZONS_MINUTES[0],
        actual_price=101.0,
        long_return_pct=long_return_pct,
        short_return_pct=short_return_pct,
        best_action=best_action,
        missed_opportunity=best_action in {"long", "short"},
        created_at=created_at,
    )


class _Classifier:
    named_steps = {"model": SimpleNamespace(classes_=[0, 1])}

    def __init__(self, positive_probability: float) -> None:
        self.positive_probability = positive_probability

    def predict_proba(self, values: object) -> np.ndarray:
        return np.array([[1.0 - self.positive_probability, self.positive_probability]])


class _Regressor:
    def __init__(
        self,
        prediction: float,
        *,
        tree_predictions: tuple[float, ...] | None = None,
    ) -> None:
        self.prediction = prediction
        spread = max(abs(prediction) * 0.01, 0.001)
        member_predictions = tree_predictions or (
            prediction - spread,
            prediction + spread,
        )
        self.named_steps = {
            "imputer": SimpleNamespace(transform=lambda values: values),
            "model": SimpleNamespace(
                estimators_=[
                    SimpleNamespace(predict=lambda _values, value=value: np.array([value]))
                    for value in member_predictions
                ]
            ),
        }

    def predict(self, values: object) -> np.ndarray:
        return np.array([self.prediction])


def _shadow_row(
    row_id: int,
    *,
    action: str = "hold",
    best_action: str = "hold",
    missed: bool = False,
    confidence: float = 0.7,
    feature_snapshot: dict[str, object] | None = None,
    created_at: datetime | None = None,
) -> SimpleNamespace:
    row_created_at = created_at or datetime(2026, 6, 23, 3, row_id % 60, tzinfo=UTC)
    due_at = row_created_at + timedelta(minutes=30)
    decision_id = row_id + 10_000
    cost_complete_features: dict[str, object] = {
        "current_price": 100.0,
        "spread_pct": 0.01,
        "round_trip_fee_pct": 0.08,
        "funding_rate": 0.0,
        "funding_interval_minutes": 480.0,
        "training_market_fact_contract": _clean_training_market_fact_contract(due_at),
    }
    cost_complete_features.update(feature_snapshot or {})
    cost_complete_features.setdefault(
        "training_label_contract",
        _clean_training_label_contract(
            row_id,
            due_at,
            decision_id=decision_id,
            long_return_pct=0.16 if best_action == "long" else -0.06,
            short_return_pct=0.14 if best_action == "short" else -0.05,
            best_action=best_action,
        ),
    )
    seal_synthetic_feature_availability(
        cost_complete_features,
        decision_at=row_created_at,
    )
    return SimpleNamespace(
        id=row_id,
        decision_id=decision_id,
        label_version=SHADOW_LABEL_VERSION,
        created_at=row_created_at,
        symbol=f"TEST{row_id}/USDT",
        analysis_type="market",
        decision_action=action,
        decision_confidence=confidence,
        horizon_minutes=30,
        feature_snapshot=cost_complete_features,
        long_return_pct=0.16 if best_action == "long" else -0.06,
        short_return_pct=0.14 if best_action == "short" else -0.05,
        best_action=best_action,
        missed_opportunity=missed,
        due_at=due_at,
    )


def _training_frame(row_count: int = 80) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for idx in range(row_count):
        row = {key: 0.0 for key in FEATURE_KEYS}
        row.update(
            {
                "id": idx + 1,
                "decision_group": f"shadow_decision:{idx + 1}",
                "label_timestamp": (
                    datetime(2026, 7, 14, tzinfo=UTC) + timedelta(minutes=idx * 61)
                ).isoformat(),
                "horizon_minutes": 30,
                "symbol": "BTC/USDT" if idx % 2 == 0 else "ETH/USDT",
                "long_return_pct": 0.2 if idx % 4 == 0 else -0.05,
                "short_return_pct": 0.18 if idx % 4 == 1 else -0.04,
                "long_win": int(idx % 4 == 0),
                "short_win": int(idx % 4 == 1),
                "long_execution_cost_pct": 0.08,
                "short_execution_cost_pct": 0.08,
                "long_mfe_pct": 0.24 if idx % 4 == 0 else 0.03,
                "long_mae_pct": 0.03 if idx % 4 == 0 else 0.12,
                "short_mfe_pct": 0.22 if idx % 4 == 1 else 0.03,
                "short_mae_pct": 0.03 if idx % 4 == 1 else 0.11,
                "long_stop_loss_triggered": int(idx % 4 != 0),
                "short_stop_loss_triggered": int(idx % 4 != 1),
                "long_take_profit_triggered": int(idx % 4 == 0),
                "short_take_profit_triggered": int(idx % 4 == 1),
                "long_first_touch": "take_profit" if idx % 4 == 0 else "stop_loss",
                "short_first_touch": "take_profit" if idx % 4 == 1 else "stop_loss",
                "label_contract_version": SHADOW_LABEL_VERSION,
                "label_maturity_status": "matured",
                "feature_contract_version": ml_signal_module.FEATURE_CONTRACT_VERSION,
                "sample_weight": 1.0,
                "data_quality_status": "included",
                "data_quality_score": 1.0,
                "quality_reasons": [],
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _multi_horizon_partition_frame(
    decision_count: int,
    *,
    spacing_minutes: int = 5,
    horizons: tuple[int, ...] = (10, 60),
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    decision_start = datetime(2026, 7, 24, tzinfo=UTC)
    row_id = 0
    for decision_index in range(decision_count):
        decision_at = decision_start + timedelta(minutes=decision_index * spacing_minutes)
        for horizon in horizons:
            row_id += 1
            rows.append(
                {
                    "id": row_id,
                    "decision_group": f"shadow_decision:{decision_index + 1}",
                    "decision_timestamp": decision_at.isoformat(),
                    "label_timestamp": (decision_at + timedelta(minutes=horizon)).isoformat(),
                    "horizon_minutes": horizon,
                }
            )
    return pd.DataFrame(rows)


def _authoritative_trade_sample() -> dict[str, object]:
    return {
        "symbol": "BTC/USDT",
        "side": "long",
        "sample_weight": 1.0,
        "profit_supervision": {
            "version": PROFIT_SUPERVISION_VERSION,
            "tasks": {
                COUNTERFACTUAL_EXECUTION_COST_TASK: {
                    "eligible": True,
                    "total_cost_pct": 0.08,
                    "slippage_pct": 0.03,
                },
                AUTHORITATIVE_REALIZED_RETURN_TASK: {
                    "eligible": True,
                    "side": "long",
                    PROFIT_TRAINING_TARGET: 0.4,
                    "hold_minutes": 30.0,
                },
            },
        },
    }


def _ml_training_metadata(
    *,
    artifact_persisted: bool,
    ready: bool,
    completed_sample_count: int = 1300,
) -> dict[str, object]:
    top_return = 0.16 if ready else -0.08
    bottom_return = -0.03 if ready else -0.12
    now = datetime.now(UTC).isoformat()
    return _with_return_objective(
        {
            "version": now,
            "trained_at": now,
            "sample_count": 1200,
            "test_count": 240,
            "last_trained_completed_shadow_sample_count": completed_sample_count,
            "training_run_mode": "persist" if artifact_persisted else "dry_run",
            "artifact_persisted": artifact_persisted,
            "feature_contract_version": ml_signal_module.FEATURE_CONTRACT_VERSION,
            "shadow_selection_policy": ml_training_dataset.SHADOW_SELECTION_POLICY_VERSION,
            "multitask_prediction_contract_version": (
                ml_signal_module.MULTITASK_PREDICTION_CONTRACT_VERSION
            ),
            "last_trained_completed_shadow_decision_group_count": 80,
            "training_distribution_profile": ml_signal_module._training_distribution_profile(
                _training_frame()
            ),
            "quality_report": {
                "data_quality_version": DATA_QUALITY_VERSION,
                "totals": {"total": 1200, "included": 1200, "downweighted": 0, "excluded": 0},
            },
            "training_window_composition": {
                "sample_count": 1200,
                "decision_action_counts": {"long": 600, "short": 600},
                "best_action_counts": {"long": 600, "short": 600},
            },
            "metrics": {
                "long_auc": 0.64,
                "short_auc": 0.63,
                "long_pr_auc": 0.60,
                "short_pr_auc": 0.59,
                "long_accuracy": 0.61,
                "short_accuracy": 0.60,
                "top_long_avg_return_pct": top_return,
                "bottom_long_avg_return_pct": bottom_return,
                "top_short_avg_return_pct": top_return,
                "bottom_short_avg_return_pct": bottom_return,
                "top_long_win_rate": 0.72 if ready else 0.48,
                "bottom_long_win_rate": 0.41 if ready else 0.52,
                "top_short_win_rate": 0.71 if ready else 0.47,
                "bottom_short_win_rate": 0.40 if ready else 0.51,
            },
        }
    )


def test_train_from_frame_can_evaluate_without_persisting_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "winrate_model.joblib"
    metadata_path = tmp_path / "winrate_model_metadata.json"
    monkeypatch.setattr(ml_signal_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(ml_signal_module, "METADATA_PATH", metadata_path)

    metadata = train_from_frame(
        _training_frame(),
        completed_sample_count=80,
        trade_samples=[_authoritative_trade_sample()],
        persist_artifact=False,
    )

    assert metadata["artifact_persisted"] is False
    assert metadata["training_run_mode"] == "dry_run"
    assert metadata["artifact_policy_id"] == PHASE3_ARTIFACT_POLICY_ID
    assert metadata["phase"] == "phase3_model_factory"
    assert metadata["training_policy"] == CURRENT_TRAINING_EPOCH_POLICY
    assert metadata["trade_sample_cursor_policy"] == CURRENT_TRAINING_EPOCH_POLICY
    assert metadata["training_mode"] == "walk_forward"
    assert metadata["model_stage"] == "candidate"
    assert len(metadata["training_data_sha256"]) == 64
    assert len(metadata["source_code_sha256"]) == 64
    assert metadata["walk_forward_report"]["status"] == "complete"
    assert metadata["walk_forward_report"]["model_refit_per_fold"] is True
    assert metadata["walk_forward_report"]["decision_group_disjoint"] is True
    assert metadata["walk_forward_report"]["chronological_label_disjoint"] is True
    assert all(
        fold["decision_group_overlap_count"] == 0
        for fold in metadata["walk_forward_report"]["folds"]
    )
    assert all(
        fold["training_label_end"] < fold["validation_decision_start"]
        for fold in metadata["walk_forward_report"]["folds"]
    )
    assert metadata["artifact_activation_manifest"]["live_ml_ready"] is False
    assert metadata["live_promotion_manifest"]["status"] == "not_issued"
    assert metadata["profit_supervision_report"]["actual_execution_cost_sample_count"] == 1
    assert metadata["profit_supervision_report"]["actual_realized_return_sample_count"] == 1
    assert (
        metadata["profit_supervision_report"]["authoritative_realized_trade"][
            PROFIT_TRAINING_TARGET
        ]["count"]
        == 1
    )
    assert (
        "net_return_after_cost_pct"
        not in metadata["profit_supervision_report"]["authoritative_realized_trade"]
    )
    assert (
        metadata["quality_report"]["profit_supervision"]["actual_realized_return_sample_count"] == 1
    )
    assert metadata["promotion_flow"] == PHASE3_REQUIRED_PROMOTION_FLOW
    assert not model_path.exists()
    assert not metadata_path.exists()


def test_train_from_frame_persists_and_loads_registry_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    registry = ModelArtifactRegistry(
        root=tmp_path / "model_artifacts",
        model_id="local_ml_profit_quality",
    )
    monkeypatch.setattr(ml_signal_module, "ML_SIGNAL_ARTIFACT_REGISTRY", registry)

    metadata = train_from_frame(
        _training_frame(),
        completed_sample_count=80,
        persist_artifact=True,
    )
    assert metadata["artifact_registry_version"] == ARTIFACT_REGISTRY_VERSION
    assert metadata["artifact_sha256"]
    assert metadata["metrics"]["long_accuracy"] is not None
    assert metadata["metrics"]["short_accuracy"] is not None
    assert registry.candidate_path.exists()
    assert not registry.current_path.exists()

    registry.promote_candidate(
        {
            "activation_stage": "shadow",
            "readiness_state": "degraded",
            "live_ml_ready": False,
            "blocking_reasons": ["test_shadow_activation"],
        }
    )
    service = MLSignalService(artifact_registry=registry)
    status = service.status()

    assert registry.current_path.exists()
    assert status["available"] is True
    assert status["live_ml_ready"] is False
    assert (
        status["paper_model_eligible"] is status["strategy_blueprint"]["paper_execution_eligible"]
    )
    assert status["paper_trading_permission"] is status["paper_model_eligible"]
    assert status["artifact_registry"]["available"] is True
    assert status["artifact_registry"]["sha256"] == metadata["artifact_sha256"]
    metadata_status = service.status_metadata()
    assert (
        metadata_status["paper_model_eligible"]
        is metadata_status["strategy_blueprint"]["paper_execution_eligible"]
    )
    assert metadata_status["paper_trading_permission"] is metadata_status["paper_model_eligible"]
    governance = status["governance_report"]
    assert governance["artifact_quality_fingerprint"] == governance["quality_fingerprint"]
    assert governance["artifact_matches_quality"] is True
    assert governance["requires_artifact_refresh"] is False


def test_train_from_frame_binds_exact_market_fact_training_view_contract() -> None:
    report = quality_report(
        {
            "shadow": [
                {
                    "data_quality_status": "included",
                    "sample_weight": 1.0,
                    "quality_reasons": [],
                    "features": {
                        "training_market_fact_contract": (_clean_training_market_fact_contract())
                    },
                }
            ]
        }
    )

    metadata = train_from_frame(
        _training_frame(),
        completed_sample_count=80,
        training_quality_report=report,
        persist_artifact=False,
    )

    assert metadata["market_fact_contract"] == report["market_fact_contract"]
    assert metadata["market_fact_contract"]["status"] == "clean"
    assert metadata["market_fact_contract"]["provenance"]["data_fingerprint"]


@pytest.mark.parametrize("executable", [True, False])
def test_artifact_quality_binds_fitted_rows_instead_of_candidate_cohort(
    executable: bool,
) -> None:
    frame = _training_frame(80)
    contracts = [_clean_training_market_fact_contract() for _ in range(80)]
    contracts[0]["executable_market_fact_verified"] = executable
    frame["training_market_fact_contract"] = contracts
    candidate_report = quality_report(
        {
            "shadow": [
                {
                    "data_quality_status": "included",
                    "sample_weight": 1.0,
                    "features": {
                        "training_market_fact_contract": {
                            **_clean_training_market_fact_contract(),
                            "executable_market_fact_verified": not executable,
                        }
                    },
                }
            ],
        }
    )
    reduced = ml_signal_module._reduced_training_frame(frame, 0.5)
    # Keep the failed assertion inside the reduced frame when present.
    reduced.at[reduced.index[0], "training_market_fact_contract"] = contracts[0]

    metadata = train_from_frame(
        reduced,
        training_quality_report=candidate_report,
        persist_artifact=False,
    )

    contract = metadata["market_fact_contract"]
    assert contract["assertions"]["executable_market_fact_verified"] is executable
    assert contract["provenance"]["sample_count"] == len(reduced) == 40
    assert metadata["quality_report"]["totals"]["total"] == 40
    assert metadata["candidate_quality_report"] == candidate_report
    assert metadata["artifact_quality_scope"] == (
        "training_and_holdout_rows_excluding_purged_labels"
    )


def test_build_training_frame_retains_original_quality_and_cost_evidence() -> None:
    row = _shadow_row(1, best_action="long")

    frame = build_training_frame([row])

    sample = frame.iloc[0]["training_quality_sample"]
    assert sample["features"]["round_trip_fee_pct"] == 0.08
    assert sample["features"]["funding_interval_minutes"] == 480.0
    assert (
        sample["features"]["training_label_contract"]
        == (row.feature_snapshot["training_label_contract"])
    )
    assert sample["profit_learning_labels"]
    assert (
        sample["profit_supervision"]["tasks"][COUNTERFACTUAL_EXECUTION_COST_TASK]["eligible"]
        is True
    )


def test_training_replay_uses_recomputed_fee_after_side_without_mutating_raw_label() -> None:
    row = _shadow_row(1, best_action="long")
    row.long_return_pct = 0.01
    row.short_return_pct = -0.01
    # This is an old sealed outcome's optimal side. The current derived cost
    # policy can change it; original audit evidence must remain intact.
    frame = build_training_frame([row])
    assert frame.iloc[0]["best_action"] == "hold"
    assert row.best_action == "long"


def test_train_from_frame_reports_score_bucket_diagnostic_segments() -> None:
    primary = ml_signal_module.PRIMARY_PREDICTION_HORIZON_MINUTES
    frame = _training_frame(120)
    frame["decision_action"] = ["hold", "long", "short"] * 40
    frame["best_action"] = ["short", "hold", "long"] * 40
    frame["horizon_minutes"] = [primary, 5, 15] * 40
    frame["data_quality_status"] = ["included", "downweighted", "included"] * 40
    frame["sample_weight"] = [1.0, 0.35, 0.8] * 40
    frame["quality_reasons"] = [
        [],
        ["hold_observation_downweighted"],
        ["wide_spread_feature"],
    ] * 40

    metadata = train_from_frame(
        frame,
        completed_sample_count=120,
        persist_artifact=False,
    )

    diagnostics = metadata["score_bucket_diagnostics"]
    for side in ("long", "short"):
        assert set(diagnostics[side]) == {"top", "bottom"}
        for bucket in ("top", "bottom"):
            summary = diagnostics[side][bucket]
            assert summary["count"] > 0
            assert "avg_return_pct" in summary
            assert "win_rate" in summary
            assert "avg_sample_weight" in summary
            assert summary["action_counts"]
            assert summary["best_action_counts"]
            assert summary["horizon_counts"]
            assert summary["data_quality_status_counts"]
            assert isinstance(summary["top_quality_reasons"], list)
    assert set(diagnostics["long"]["top"]["horizon_counts"]) == {str(primary)}


@pytest.mark.parametrize("sample_count", [1, 5, 100, 400])
def test_holdout_diagnostics_describe_the_exact_promotion_score_buckets(
    sample_count: int,
) -> None:
    scores = np.arange(sample_count, dtype=float)
    returns = np.where(scores >= sample_count - int(np.sqrt(sample_count)), 1.0, -0.5)
    frame = pd.DataFrame(
        {
            "horizon_minutes": ml_signal_module.PRIMARY_PREDICTION_HORIZON_MINUTES,
            "decision_group": [f"decision-{index}" for index in range(sample_count)],
            **{
                key: value
                for side in ("long", "short")
                for key, value in {
                    f"{side}_return_pct": returns,
                    f"{side}_execution_cost_pct": np.full(sample_count, 0.1),
                    f"{side}_win": (returns > 0.1).astype(int),
                    f"{side}_tail_loss": (returns - 0.1 < -0.4).astype(int),
                }.items()
            },
        },
        index=np.arange(sample_count) * 3 + 7,
    )
    result = ml_signal_module._holdout_return_evaluation(
        frame,
        long_win_scores=np.full(sample_count, 0.5),
        short_win_scores=np.full(sample_count, 0.5),
        long_expected_scores=scores,
        short_expected_scores=scores,
        tail_scales={"long": 0.4, "short": 0.4},
    )

    for side in ("long", "short"):
        for bucket in ("top", "bottom"):
            diagnostic = result["score_bucket_diagnostics"][side][bucket]
            evidence = result["return_buckets"][side][bucket]
            assert diagnostic["count"] == evidence["count"]
            assert diagnostic["avg_return_pct"] == pytest.approx(evidence["avg_return_pct"])
            assert diagnostic["tail_loss_rate"] == pytest.approx(evidence["tail_loss_rate"])
            assert diagnostic["win_rate"] == pytest.approx(
                result["metrics"][f"{bucket}_{side}_win_rate"]
            )


def test_train_from_frame_holdout_quality_metrics_use_fee_after_returns() -> None:
    frame = _training_frame(120)
    for side in ("long", "short"):
        frame[f"{side}_return_pct"] = 0.20
        frame[f"{side}_execution_cost_pct"] = 0.30

    metadata = train_from_frame(
        frame,
        completed_sample_count=120,
        persist_artifact=False,
    )

    contract = metadata["holdout_return_metric_contract"]
    assert contract["version"] == HOLDOUT_RETURN_METRIC_CONTRACT_VERSION
    assert contract["realized_return_basis"] == HOLDOUT_REALIZED_RETURN_BASIS
    assert contract["score_basis"] == HOLDOUT_SCORE_BASIS
    for side in ("long", "short"):
        metrics = metadata["metrics"]
        assert metrics[f"top_{side}_avg_return_pct"] == pytest.approx(-0.10)
        assert metrics[f"bottom_{side}_avg_return_pct"] == pytest.approx(-0.10)
        assert metrics[f"top_{side}_median_return_pct"] == pytest.approx(-0.10)
        assert metrics[f"top_{side}_return_lcb_pct"] == pytest.approx(-0.10)
        assert metrics[f"top_{side}_profit_factor"] == pytest.approx(0.0)
        assert metrics[f"top_{side}_cvar_10_pct"] == pytest.approx(-0.10)
        for bucket in ("top", "bottom"):
            diagnostic = metadata["score_bucket_diagnostics"][side][bucket]
            assert diagnostic["avg_return_pct"] == pytest.approx(-0.10)
            assert diagnostic["return_basis"] == HOLDOUT_REALIZED_RETURN_BASIS


def test_entry_evaluation_cannot_replace_losing_signals_with_profitable_rankings() -> None:
    rows = {
        side: [
            {
                "decision_group": str(index),
                "score": -1.0 if index else 1.0,
                "return_pct": 2.0 if index else -3.0,
            }
            for index in range(100)
        ]
        for side in ("long", "short")
    }
    rank = ml_signal_module._return_evidence(ml_signal_module._select_top_return_rows(rows["long"]))
    report = ml_signal_module._entry_return_evaluation(rows)
    assert rank["avg_return_pct"] > 0
    assert report["sides"]["long"]["count"] == 1
    assert report["sides"]["long"]["avg_return_pct"] == -3.0
    assert report["sides"]["long"]["promotion_math_ready"] is False
    assert report["sides"]["short"]["count"] == 0
    assert report["execution_replay_complete"] is False


def test_ml_readiness_rejects_unversioned_holdout_return_metrics() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    metadata.pop("holdout_return_metric_contract")

    readiness = build_ml_readiness_report(metadata, {"enabled": True})

    codes = {item["code"] for item in readiness["blocking_reasons"]}
    assert "artifact_holdout_return_metric_contract_incompatible" in codes
    assert readiness["live_ml_ready"] is False


def test_training_data_fingerprint_is_order_independent_and_content_bound() -> None:
    frame = _training_frame(12)
    shuffled = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)

    original = _training_data_sha256(frame)
    assert _training_data_sha256(shuffled) == original

    changed = frame.copy()
    changed.loc[0, "long_return_pct"] = 9.0
    assert _training_data_sha256(changed) != original


def test_tail_policy_is_derived_only_from_chronological_training_partition() -> None:
    baseline = _training_frame(40)
    changed_holdout = baseline.copy()
    changed_holdout.loc[20:, "long_return_pct"] = -999.0
    changed_holdout.loc[20:, "short_return_pct"] = -777.0

    baseline_metadata = train_from_frame(baseline, persist_artifact=False)
    changed_metadata = train_from_frame(changed_holdout, persist_artifact=False)

    for side in ("long", "short"):
        assert {
            key: value
            for key, value in changed_metadata["tail_loss_policy"][side].items()
            if key != "generated_at"
        } == {
            key: value
            for key, value in baseline_metadata["tail_loss_policy"][side].items()
            if key != "generated_at"
        }
    assert all(
        side_report["training_tail_loss_policy"]["observation_window"]
        == "walk_forward_training_groups_only"
        for fold in changed_metadata["walk_forward_report"]["folds"]
        for side_report in fold["sides"].values()
    )


def test_walk_forward_purges_unavailable_decision_groups_on_primary_horizon() -> None:
    primary = ml_signal_module.PRIMARY_PREDICTION_HORIZON_MINUTES
    rows: list[dict[str, object]] = []
    decision_start = datetime(2026, 7, 14, tzinfo=UTC)
    row_id = 0
    for decision_index in range(30):
        # Space decisions closer than the fitted horizon so the latest labels
        # are unavailable at the next decision boundary and must be purged.
        decision_at = decision_start + timedelta(minutes=decision_index * (primary - 40))
        for horizon in (primary, 5):
            row_id += 1
            row: dict[str, object] = {key: 0.0 for key in FEATURE_KEYS}
            row.update(
                {
                    "id": row_id,
                    "decision_group": f"shadow_decision:{decision_index + 1}",
                    "decision_timestamp": decision_at.isoformat(),
                    "label_timestamp": (decision_at + timedelta(minutes=horizon)).isoformat(),
                    "horizon_minutes": horizon,
                    "symbol": "BTC/USDT" if decision_index % 2 == 0 else "ETH/USDT",
                    "long_return_pct": 0.3 if decision_index % 3 == 0 else -0.1,
                    "short_return_pct": 0.25 if decision_index % 3 == 1 else -0.08,
                    "long_execution_cost_pct": 0.05,
                    "short_execution_cost_pct": 0.05,
                    "sample_weight": 1.0,
                }
            )
            rows.append(row)

    report = ml_signal_module._walk_forward_return_report(pd.DataFrame(rows))

    assert report["status"] == "complete"
    assert report["version"] == ml_signal_module.WALK_FORWARD_REPORT_VERSION
    assert report["chronological_label_disjoint"] is True
    assert report["initial_training_fraction"] == pytest.approx(0.20)
    assert report["fitted_horizons"] == [primary]
    assert report["unfitted_horizon_diagnostics"] == {
        "5": {
            "sample_count": 30,
            "fitted": False,
            "evidence_eligible": False,
            "excluded_reason": "primary_horizon_isolation",
        }
    }
    assert all(fold["horizon_minutes"] == primary for fold in report["folds"])
    assert all(
        fold["training_decision_group_count"]
        >= report["minimum_initial_training_decision_group_count"]
        for fold in report["folds"]
    )
    assert any(fold["purged_training_decision_group_count"] > 0 for fold in report["folds"])
    assert all(
        fold["training_label_end"] < fold["validation_decision_start"]
        and fold["decision_group_overlap_count"] == 0
        for fold in report["folds"]
    )


def test_walk_forward_report_requires_primary_horizon_training_data() -> None:
    frame = _training_frame(40)
    frame["horizon_minutes"] = 5

    report = ml_signal_module._walk_forward_return_report(frame)

    assert report["status"] == "primary_prediction_horizon_unavailable"
    assert report["primary_horizon_available"] is False
    assert report["folds"] == []
    assert report["source_horizons"] == [5]
    assert report["mixed_horizon_fit_allowed"] is False


def test_decision_group_partition_reports_purged_immature_training_data() -> None:
    partition = decision_group_partition(_multi_horizon_partition_frame(20))

    assert partition.report["ready"] is False
    assert partition.report["reason"] == "decision_group_training_partition_immature"
    assert partition.report["decision_group_count"] == 20
    assert partition.report["candidate_training_decision_group_count"] == 16
    assert partition.report["train_decision_group_count"] == 4
    assert partition.report["train_sample_count"] == 8
    assert partition.report["purged_training_decision_group_count"] == 12
    assert partition.report["purged_training_sample_count"] == 24
    assert partition.report["holdout_decision_group_count"] == 4


def test_partition_balances_retained_groups_across_dense_four_hour_labels() -> None:
    frame = _multi_horizon_partition_frame(
        400,
        spacing_minutes=1,
        horizons=(240,),
    )
    partition = decision_group_partition(frame)

    assert partition.report["ready"] is True
    assert partition.report["train_sample_count"] == 80
    assert partition.report["holdout_sample_count"] == 80
    assert partition.report["purged_training_sample_count"] == 240
    assert partition.report["training_label_end"] < partition.report["holdout_decision_start"]
    assert set(partition.train["decision_group"]).isdisjoint(partition.holdout["decision_group"])
    assert ml_signal_module.decision_group_partition_errors(partition.report) == []

    changed = frame.sample(frac=1, random_state=42).reset_index(drop=True)
    changed["long_return_pct"] = np.linspace(-999.0, 999.0, len(changed))
    changed["short_return_pct"] = -changed["long_return_pct"]
    changed["best_action"] = "short"
    repeated = decision_group_partition(changed)
    assert repeated.report == partition.report
    assert repeated.train["id"].tolist() == partition.train["id"].tolist()
    assert repeated.holdout["id"].tolist() == partition.holdout["id"].tolist()


def test_partition_keeps_all_horizons_of_each_group_together_after_balancing() -> None:
    partition = decision_group_partition(_multi_horizon_partition_frame(30))

    assert partition.report["ready"] is True
    assert partition.report["train_decision_group_count"] == 9
    assert partition.report["train_sample_count"] == 18
    assert partition.report["holdout_decision_group_count"] == 9
    assert partition.report["holdout_sample_count"] == 18
    assert partition.report["purged_training_sample_count"] == 24
    assert partition.train.groupby("decision_group")["horizon_minutes"].nunique().eq(2).all()
    assert partition.holdout.groupby("decision_group")["horizon_minutes"].nunique().eq(2).all()


def test_decision_group_partition_rejects_single_training_decision_group() -> None:
    partition = decision_group_partition(
        _multi_horizon_partition_frame(
            4,
            spacing_minutes=20,
            horizons=(30,),
        )
    )

    assert partition.report["ready"] is False
    assert partition.report["reason"] == "decision_group_training_partition_immature"
    assert partition.report["train_decision_group_count"] == 1
    assert partition.report["train_sample_count"] == 1
    assert partition.report["purged_training_decision_group_count"] == 1


def test_decision_group_partition_is_strictly_time_disjoint_when_ready() -> None:
    partition = decision_group_partition(_training_frame(40))

    assert partition.report["ready"] is True
    assert partition.report["train_sample_count"] == 20
    assert partition.report["holdout_sample_count"] == 20
    assert partition.report["decision_group_overlap_count"] == 0
    assert partition.report["chronological_label_disjoint"] is True
    assert partition.report["training_label_end"] < partition.report["holdout_decision_start"]


def test_old_champion_without_partition_contract_cannot_enter_comparison(
    tmp_path: Path,
) -> None:
    old_champion = ResolvedModelArtifact(
        model_id="local_ml_profit_quality",
        version="old-canary",
        model_path=tmp_path / "model.joblib",
        metadata_path=tmp_path / "metadata.json",
        manifest_path=tmp_path / "manifest.json",
        sha256="a" * 64,
        manifest={"sample_count": 46},
        pointer_role="current",
        pointer_path=tmp_path / "current.json",
        activation_manifest={"activation_stage": "canary"},
    )

    manifest, stage, errors = _champion_comparison_inputs(old_champion)

    assert manifest is None
    assert stage is None
    assert "partition_report_missing" in errors


def test_champion_missing_separated_cost_model_cannot_block_candidate(
    tmp_path: Path,
) -> None:
    metadata = _with_return_objective(
        {
            "decision_group_partition": decision_group_partition(_training_frame(40)).report,
        }
    )
    model_path = tmp_path / "model.joblib"
    dump_trusted_joblib(
        {
            "metadata": metadata,
            "long_regressor": object(),
            "short_regressor": object(),
            "long_cost_regressor": object(),
            "feature_keys": FEATURE_KEYS,
        },
        model_path,
        trusted_root=tmp_path,
    )
    champion = ResolvedModelArtifact(
        model_id="local_ml_profit_quality",
        version="legacy-without-short-cost-model",
        model_path=model_path,
        metadata_path=tmp_path / "metadata.json",
        manifest_path=tmp_path / "manifest.json",
        sha256="a" * 64,
        manifest=metadata,
        pointer_role="current",
        pointer_path=tmp_path / "current.json",
        activation_manifest={"activation_stage": "canary"},
    )

    manifest, stage, errors = _champion_comparison_inputs(champion)

    assert manifest is None
    assert stage is None
    assert "artifact_model_component_missing:short_cost_regressor" in errors


def _paired_test_artifact(
    tmp_path: Path,
    frame: pd.DataFrame,
    *,
    role: str,
    sign: float,
    cutoff_index: int,
) -> ResolvedModelArtifact:
    root = tmp_path / role
    root.mkdir()
    metadata = {
        "training_data_sha256": ("a" if role == "candidate" else "b") * 64,
        "primary_prediction_horizon_minutes": 30,
        "decision_group_partition": {
            "training_label_end": frame.iloc[cutoff_index]["label_timestamp"],
            "holdout_decision_start": (
                pd.Timestamp(frame.iloc[40]["label_timestamp"]) - pd.Timedelta(minutes=30)
            ).isoformat(),
        },
        "tail_loss_scale_pct": {"long": 0.1, "short": 0.1},
    }
    train = frame.iloc[: cutoff_index + 1]
    x = train[FEATURE_KEYS]
    bundle = {"metadata": metadata}
    for side, direction in (("long", sign), ("short", -sign)):
        market = ml_signal_module._make_regressor(train["returns_1"])
        market.fit(x, train["returns_1"] * direction)
        cost = ml_signal_module._make_regressor(pd.Series(0.08, index=train.index))
        cost.fit(x, pd.Series(0.08, index=train.index))
        tail = ml_signal_module._make_classifier(pd.Series(0, index=train.index))
        tail.fit(x, pd.Series(0, index=train.index))
        bundle.update(
            {
                f"{side}_regressor": market,
                f"{side}_cost_regressor": cost,
                f"{side}_tail_classifier": tail,
            }
        )
    model_path = root / "model.joblib"
    dump_trusted_joblib(bundle, model_path, trusted_root=root)
    return ResolvedModelArtifact(
        model_id="local_ml_profit_quality",
        version=role,
        model_path=model_path,
        metadata_path=root / "metadata.json",
        manifest_path=root / "manifest.json",
        manifest=metadata,
        sha256=metadata["training_data_sha256"],
        pointer_role=role,
        pointer_path=root / "pointer.json",
        activation_manifest={"activation_stage": "shadow"},
    )


def test_paired_comparison_scores_both_frozen_models_after_both_fit_cutoffs(
    tmp_path: Path,
) -> None:
    frame = _training_frame()
    frame["returns_1"] = np.linspace(-1, 1, len(frame))
    frame["long_return_pct"] = frame["returns_1"]
    frame["short_return_pct"] = -frame["returns_1"]
    candidate = _paired_test_artifact(
        tmp_path,
        frame,
        role="candidate",
        sign=1,
        cutoff_index=39,
    )
    champion = _paired_test_artifact(
        tmp_path,
        frame,
        role="champion",
        sign=-1,
        cutoff_index=50,
    )
    report = ml_signal_module._paired_artifact_return_evaluation(frame, candidate, champion)

    assert report["ready"] is True
    assert report["sample_count"] == 29
    assert report["chronological_label_disjoint"] is True
    assert report["evaluation_decision_start"] > report["training_label_end"]
    assert report["independent_profitability_exam"] is False
    assert report["candidate"]["long"]["count"] == 29
    assert report["champion"]["long"]["count"] == 0
    assert report["candidate"]["short"]["count"] == 0
    assert report["champion"]["short"]["count"] == 29
    expected = (frame.iloc[51:]["long_return_pct"] - 0.08).mean()
    assert report["candidate"]["long"]["avg_return_pct"] == pytest.approx(expected)
    assert report["candidate_ranking_diagnostics"]["long"]["avg_return_pct"] == pytest.approx(
        (frame.iloc[-5:]["long_return_pct"] - 0.08).mean()
    )
    repeated = ml_signal_module._paired_artifact_return_evaluation(
        frame.iloc[::-1],
        candidate,
        champion,
    )
    assert repeated["evaluation_data_sha256"] == report["evaluation_data_sha256"]


def test_paired_comparison_cannot_use_champion_training_rows(tmp_path: Path) -> None:
    frame = _training_frame()
    candidate = _paired_test_artifact(
        tmp_path,
        frame,
        role="candidate",
        sign=1,
        cutoff_index=39,
    )
    champion = _paired_test_artifact(
        tmp_path,
        frame,
        role="champion",
        sign=-1,
        cutoff_index=78,
    )
    report = ml_signal_module._paired_artifact_return_evaluation(frame, candidate, champion)

    assert report["ready"] is False
    assert report["reason"] == "common_unfitted_holdout_too_small"
    assert report["sample_count"] == 1
    assert "candidate" not in report


def test_incompatible_registered_artifact_keeps_manifest_evidence_in_status(
    tmp_path: Path,
) -> None:
    metadata = _with_return_objective(
        {
            "artifact_version": "legacy-separated-supervision",
            "training_data_sha256": "b" * 64,
            "quality_report": {
                "data_quality_version": "legacy-quality-contract",
                "totals": {"total": 42, "included": 40, "excluded": 2},
            },
        }
    )
    metadata["profit_supervision_version"] = "legacy-combined-supervision"
    model_path = tmp_path / "model.joblib"
    dump_trusted_joblib(
        {"metadata": metadata},
        model_path,
        trusted_root=tmp_path,
    )
    pointer_path = tmp_path / "current.json"
    pointer_path.write_text("{}", encoding="utf-8")
    artifact = ResolvedModelArtifact(
        model_id="local_ml_profit_quality",
        version="legacy-separated-supervision",
        model_path=model_path,
        metadata_path=tmp_path / "metadata.json",
        manifest_path=tmp_path / "manifest.json",
        sha256="c" * 64,
        manifest=metadata,
        pointer_role="current",
        pointer_path=pointer_path,
        activation_manifest={
            "activation_stage": "canary",
            "live_ml_ready": False,
        },
    )
    registry = SimpleNamespace(
        model_root=tmp_path,
        current_path=pointer_path,
        resolve_current=lambda: artifact,
    )
    service = MLSignalService(
        artifact_registry=registry,
        training_state_store=ModelTrainingStateStore(tmp_path / "training-state.json"),
    )

    status = service.status()

    assert status["available"] is False
    assert status["status"] == "artifact_incompatible"
    assert status["model_bundle_available"] is False
    assert (
        "artifact_profit_supervision_version_mismatch" in status["model_load_diagnostic"]["details"]
    )
    assert status["artifact_registry"]["version"] == artifact.version
    assert status["training_data_sha256"] == "b" * 64
    assert status["quality_report"]["totals"]["included"] == 40
    assert status["readiness"]["blocking_reasons"][0]["code"] == ("artifact_incompatible")


def _service_with_registered_bundle(
    tmp_path: Path,
    *,
    metadata: dict,
    feature_keys: list[str],
) -> MLSignalService:
    bundle = {
        "metadata": metadata,
        "long_regressor": object(),
        "short_regressor": object(),
        "long_cost_regressor": object(),
        "short_cost_regressor": object(),
        "feature_keys": feature_keys,
    }
    model_path = tmp_path / "model.joblib"
    dump_trusted_joblib(bundle, model_path, trusted_root=tmp_path)
    pointer_path = tmp_path / "current.json"
    pointer_path.write_text("{}", encoding="utf-8")
    artifact = ResolvedModelArtifact(
        model_id="local_ml_profit_quality",
        version=str(metadata.get("artifact_version") or "test-artifact"),
        model_path=model_path,
        metadata_path=tmp_path / "metadata.json",
        manifest_path=tmp_path / "manifest.json",
        sha256="d" * 64,
        manifest=metadata,
        pointer_role="current",
        pointer_path=pointer_path,
        activation_manifest={"activation_stage": "shadow", "live_ml_ready": False},
    )
    registry = SimpleNamespace(
        model_root=tmp_path,
        current_path=pointer_path,
        resolve_current=lambda: artifact,
    )
    return MLSignalService(
        artifact_registry=registry,
        training_state_store=ModelTrainingStateStore(tmp_path / "training-state.json"),
    )


def test_old_feature_contract_is_rejected_before_sklearn_prediction(tmp_path: Path) -> None:
    metadata = _with_return_objective({"artifact_version": "old-feature-contract"})
    metadata["feature_contract_version"] = "2026-07-22.legacy-features.v1"
    service = _service_with_registered_bundle(
        tmp_path,
        metadata=metadata,
        feature_keys=FEATURE_KEYS,
    )

    prediction = service.predict({"symbol": "BTC/USDT", "current_price": 100.0})

    assert prediction["available"] is False
    assert prediction["status"] == "artifact_incompatible"
    assert prediction["model_load_diagnostic"]["details"] == [
        "artifact_feature_contract_version_mismatch"
    ]


@pytest.mark.parametrize("unit,expected", [("USD", 5.0), ("BTC", 0.0), ("", 0.0), (None, 0.0)])
def test_open_interest_feature_requires_explicit_usd_unit(unit, expected) -> None:
    snapshot = {"open_interest_value": 99_999.0}
    if unit is not None:
        snapshot["open_interest_value_unit"] = unit
    row = ml_signal_module._feature_row_from_snapshot(snapshot)
    assert row["log_open_interest_value"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "source",
    [
        "short_returns_timeframe",
        "technical_indicator_timeframe",
        "volume_ratio_timeframe",
        "entry_activity_volume_timeframe",
    ],
)
def test_ml_features_distinguish_indicator_observation_periods(source: str) -> None:
    snapshot = {"current_price": 100.0, "returns_20": 0.01, "volume_ratio": 1.2}
    one_minute = ml_signal_module._feature_row_from_snapshot({**snapshot, source: "1m"})
    five_minutes = ml_signal_module._feature_row_from_snapshot({**snapshot, source: "5m"})
    key = f"{source}_minutes"
    assert one_minute[key] == 1.0
    assert five_minutes[key] == 5.0
    assert one_minute != five_minutes
    assert one_minute["returns_20"] == five_minutes["returns_20"] == 0.01
    assert list(one_minute) == FEATURE_KEYS


@pytest.mark.parametrize(
    "timeframe,expected",
    [
        ("1h", 60.0),
        ("4H", 240.0),
        ("1D", 1440.0),
        ("", 0.0),
        (None, 0.0),
        ("garbage", 0.0),
        ("1M", 0.0),
        ("0m", 0.0),
    ],
)
def test_ml_timeframe_encoding_keeps_unknown_sources_explicit(timeframe, expected) -> None:
    row = ml_signal_module._feature_row_from_snapshot({"short_returns_timeframe": timeframe})
    assert row["short_returns_timeframe_minutes"] == expected


def test_live_and_training_feature_encoders_keep_the_same_timeframe_context() -> None:
    from data_feed.feature_vector import build_feature_vector

    indicators = {
        "returns_20": 0.01,
        "short_returns_timeframe": "1m",
        "technical_indicator_timeframe": "1h",
        "volume_ratio_timeframe": "5m",
        "entry_activity_volume_timeframe": "1m",
    }
    features = build_feature_vector("BTC/USDT", indicators=indicators)
    live = ml_signal_module._feature_row_from_feature_vector(features, horizon_minutes=240)
    frozen = ml_signal_module._feature_row_from_snapshot(
        features.to_dict(),
        horizon_minutes=240,
    )
    assert live == frozen
    assert live["short_returns_timeframe_minutes"] == 1.0
    assert live["technical_indicator_timeframe_minutes"] == 60.0
    assert live["volume_ratio_timeframe_minutes"] == 5.0
    assert live["entry_activity_volume_timeframe_minutes"] == 1.0


def test_training_frame_preserves_each_frozen_observation_period() -> None:
    snapshot = {
        "technical_indicator_timeframe": "1h",
        "short_returns_timeframe": "5m",
        "volume_ratio_timeframe": "1h",
        "entry_activity_volume_timeframe": "1m",
    }
    row = _shadow_row(1, feature_snapshot=snapshot)
    frame = build_training_frame([row])
    assert len(frame) == 1
    for source, minutes in zip(
        ml_signal_module.INDICATOR_TIMEFRAME_KEYS,
        (60, 5, 60, 1),
        strict=True,
    ):
        assert frame.iloc[0][f"{source}_minutes"] == minutes
        assert row.feature_snapshot[source] == snapshot[source]


def test_bundle_feature_columns_must_exactly_match_runtime_contract(tmp_path: Path) -> None:
    metadata = _with_return_objective({"artifact_version": "wrong-feature-columns"})
    service = _service_with_registered_bundle(
        tmp_path,
        metadata=metadata,
        feature_keys=list(reversed(FEATURE_KEYS)),
    )

    status = service.status()

    assert status["available"] is False
    assert status["status"] == "artifact_incompatible"
    assert status["model_load_diagnostic"]["details"] == ["artifact_feature_keys_mismatch"]


def test_incompatible_artifact_result_is_cached_until_pointer_or_file_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = _with_return_objective({"artifact_version": "cached-incompatible"})
    service = _service_with_registered_bundle(
        tmp_path,
        metadata=metadata,
        feature_keys=list(reversed(FEATURE_KEYS)),
    )
    original_loader = ml_signal_module.load_trusted_joblib
    load_count = 0

    def tracked_loader(*args: object, **kwargs: object) -> dict:
        nonlocal load_count
        load_count += 1
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(ml_signal_module, "load_trusted_joblib", tracked_loader)

    first = service.status()
    second = service.predict({"symbol": "BTC/USDT", "current_price": 100.0})

    assert first["status"] == "artifact_incompatible"
    assert second["status"] == "artifact_incompatible"
    assert load_count == 1


def test_leave_one_symbol_out_detects_single_symbol_profit_support() -> None:
    rows = [
        {
            "symbol": "ROBO/USDT",
            "decision_group": f"robo:{index}",
            "label_timestamp": f"2026-07-14T00:{index:02d}:00+00:00",
            "return_pct": -0.1 if index == 0 else 2.0,
            "score": 100.0 + index,
        }
        for index in range(10)
    ] + [
        {
            "symbol": "BTC/USDT",
            "decision_group": f"btc:{index}",
            "label_timestamp": f"2026-07-14T01:{index % 60:02d}:00+00:00",
            "return_pct": -1.0,
            "score": float(index),
        }
        for index in range(90)
    ]

    report = _leave_one_symbol_out_stability(rows)
    robo_removed = next(row for row in report["rows"] if row["excluded_symbol"] == "ROBO/USDT")

    assert report["stable"] is False
    assert robo_removed["evidence"]["promotion_math_ready"] is False
    assert robo_removed["evidence"]["return_lcb_pct"] < 0.0


def test_build_training_frame_preserves_diagnostic_sample_context() -> None:
    due_at = datetime(2026, 6, 23, 1, 0, tzinfo=UTC)
    row = SimpleNamespace(
        id=7,
        decision_id=10007,
        created_at=due_at,
        label_version=SHADOW_LABEL_VERSION,
        symbol="BTC/USDT",
        analysis_type="market",
        decision_action="short",
        decision_confidence=0.72,
        horizon_minutes=30,
        feature_snapshot={
            "current_price": 100.0,
            "spread_pct": 0.01,
            "taker_fee_rate": 0.0004,
            "funding_rate": 0.0001,
            "funding_interval_hours": 8,
            "abnormal_wick_count_72h": 2,
            "entry_activity_volume_ratio": 1.8,
            "notional_24h_usdt": 9999.0,
            "liquidation_risk_score": 0.42,
            "direct_sentiment_data_available": True,
            "direct_news_item_count": 3,
            "training_market_fact_contract": _clean_training_market_fact_contract(due_at),
            "training_label_contract": _clean_training_label_contract(
                7,
                due_at,
                decision_id=10007,
                long_return_pct=-0.12,
                short_return_pct=0.18,
                best_action="short",
            ),
        },
        long_return_pct=-0.12,
        short_return_pct=0.18,
        best_action="short",
        missed_opportunity=False,
        due_at=due_at,
    )
    seal_synthetic_feature_availability(
        row.feature_snapshot,
        decision_at=due_at - timedelta(minutes=30),
    )

    frame = build_training_frame([row])

    assert frame.loc[0, "decision_action"] == "short"
    assert frame.loc[0, "best_action"] == "short"
    assert bool(frame.loc[0, "missed_opportunity"]) is False
    assert frame.loc[0, "abnormal_wick_count_72h"] == 2.0
    assert frame.loc[0, "entry_activity_volume_ratio"] == 1.8
    assert frame.loc[0, "log_notional_24h_usdt"] > 3.0
    assert frame.loc[0, "liquidation_risk_score"] == 0.42
    assert frame.loc[0, "direct_sentiment_data_available"] == 1.0
    assert frame.loc[0, "direct_news_item_count"] == 3.0
    assert frame.loc[0, "label_maturity_status"] == "matured"
    assert frame.loc[0, "label_contract_version"] == SHADOW_LABEL_VERSION
    assert frame.loc[0, "short_mfe_pct"] == pytest.approx(0.18)
    assert frame.loc[0, "short_mae_pct"] == pytest.approx(0.0)
    assert frame.loc[0, "feature_contract_version"] == (ml_signal_module.FEATURE_CONTRACT_VERSION)
    assert pd.Timestamp(frame.loc[0, "decision_timestamp"]) == due_at - timedelta(minutes=30)


def test_training_splits_and_snapshot_wait_for_actual_label_availability() -> None:
    from services.ml_development_snapshot import make_development_snapshot, snapshot_frame

    decision_at = datetime(2026, 11, 1, tzinfo=UTC)
    delayed = _db_shadow_row(1, decision_at)
    available_at = delayed.due_at + timedelta(seconds=45)
    delayed.feature_snapshot["training_market_fact_contract"]["result_received_at"] = (
        available_at.isoformat()
    )
    delayed.feature_snapshot["training_label_contract"] = _clean_training_label_contract(
        delayed.id,
        delayed.due_at,
        decision_id=delayed.decision_id,
        horizon_minutes=delayed.horizon_minutes,
        available_at=available_at,
    )
    earlier = _db_shadow_row(2, decision_at - timedelta(hours=1))
    frame = build_training_frame([earlier, delayed])

    assert len(frame) == 2
    label_at = pd.Timestamp(frame.loc[frame["id"] == delayed.id, "label_timestamp"].iloc[0])
    assert label_at == available_at
    assert label_at > delayed.due_at
    before_receipt = (delayed.due_at + timedelta(seconds=20)).isoformat()
    frozen = make_development_snapshot(frame, cutoff=before_receipt)
    assert snapshot_frame(frozen, cutoff=before_receipt)["id"].tolist() == [earlier.id]
    after_receipt = (available_at + timedelta(seconds=1)).isoformat()
    frozen = make_development_snapshot(frame, cutoff=after_receipt)
    assert set(snapshot_frame(frozen, cutoff=after_receipt)["id"]) == {earlier.id, delayed.id}


@pytest.mark.asyncio
async def test_train_ml_signal_script_defaults_to_preflight_without_persist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    async def forbidden_quarantine(**_kwargs: object) -> dict[str, object]:
        raise AssertionError("dry-run must not quarantine or mutate training rows")

    async def load_rows(*, horizons: tuple[int, ...]) -> list[object]:
        assert horizons == (ml_signal_module.PRIMARY_PREDICTION_HORIZON_MINUTES,)
        return [object()]

    def quality_report(_rows: list[object]) -> dict[str, object]:
        return {"quality_report": {"totals": {"total": 1}}}

    def build_frame(_rows: list[object]) -> pd.DataFrame:
        return _training_frame()

    async def count_rows() -> int:
        return 80

    async def load_trade_samples() -> list[dict[str, object]]:
        return []

    def train_frame(_frame: pd.DataFrame, **kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {"artifact_persisted": kwargs["persist_artifact"]}

    monkeypatch.setattr(
        train_ml_signal_script, "quarantine_dirty_shadow_samples", forbidden_quarantine
    )
    monkeypatch.setattr(ml_training_dataset, "load_shadow_training_rows", load_rows)
    monkeypatch.setattr(train_ml_signal_script, "shadow_training_quality_report", quality_report)
    monkeypatch.setattr(train_ml_signal_script, "build_training_frame", build_frame)
    monkeypatch.setattr(train_ml_signal_script, "count_shadow_training_rows", count_rows)
    monkeypatch.setattr(
        train_ml_signal_script,
        "load_authoritative_trade_training_samples",
        load_trade_samples,
    )
    monkeypatch.setattr(train_ml_signal_script, "train_from_frame", train_frame)

    result = await train_ml_signal_script.run_training(skip_quarantine=False)

    assert result["training_quarantine"] == {
        "skipped": True,
        "reason": "phase3_preflight_no_quarantine_writes",
    }
    assert result["dry_run"] is True
    assert result["preflight_only"] is True
    assert result["persist_artifact_requested"] is False
    assert calls[0]["persist_artifact"] is False
    assert result["metadata"] == {"artifact_persisted": False}


@pytest.mark.asyncio
async def test_train_ml_signal_script_requires_confirmation_to_persist() -> None:
    with pytest.raises(ValueError, match="confirm_phase3_rebuild"):
        await train_ml_signal_script.run_training(
            persist_artifact=True,
            confirm_phase3_rebuild=False,
        )


@pytest.mark.asyncio
async def test_train_ml_signal_script_blocks_persist_when_okx_gate_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        train_ml_signal_script,
        "okx_training_refresh_gate",
        lambda: {
            "allowed": False,
            "reason": "okx_daily_reconciliation_training_blocked",
            "can_refresh_training": False,
        },
    )

    with pytest.raises(ValueError, match="OKX daily reconciliation blocks"):
        await train_ml_signal_script.run_training(
            persist_artifact=True,
            confirm_phase3_rebuild=True,
        )


@pytest.mark.asyncio
async def test_train_ml_signal_script_confirmed_rebuild_can_persist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    quarantine_calls: list[dict[str, object]] = []

    async def quarantine(**kwargs: object) -> dict[str, object]:
        quarantine_calls.append(kwargs)
        return {"skipped": False, "quarantined": 0}

    async def load_rows() -> list[object]:
        return [object()]

    def quality_report(_rows: list[object]) -> dict[str, object]:
        return {"quality_report": {"totals": {"total": 1}}}

    def build_frame(_rows: list[object]) -> pd.DataFrame:
        return _training_frame()

    async def count_rows() -> int:
        return 80

    async def load_trade_samples() -> list[dict[str, object]]:
        return []

    def train_frame(_frame: pd.DataFrame, **kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {"artifact_persisted": kwargs["persist_artifact"]}

    monkeypatch.setattr(
        train_ml_signal_script,
        "okx_training_refresh_gate",
        lambda: {
            "allowed": True,
            "reason": "okx_daily_reconciliation_allows_training_refresh",
            "can_refresh_training": True,
        },
    )
    monkeypatch.setattr(train_ml_signal_script, "quarantine_dirty_shadow_samples", quarantine)
    monkeypatch.setattr(train_ml_signal_script, "load_primary_horizon_training_rows", load_rows)
    monkeypatch.setattr(train_ml_signal_script, "shadow_training_quality_report", quality_report)
    monkeypatch.setattr(train_ml_signal_script, "build_training_frame", build_frame)
    monkeypatch.setattr(train_ml_signal_script, "count_shadow_training_rows", count_rows)
    monkeypatch.setattr(
        train_ml_signal_script,
        "load_authoritative_trade_training_samples",
        load_trade_samples,
    )
    monkeypatch.setattr(train_ml_signal_script, "train_from_frame", train_frame)

    result = await train_ml_signal_script.run_training(
        persist_artifact=True,
        confirm_phase3_rebuild=True,
    )

    assert quarantine_calls == [{}]
    assert calls[0]["persist_artifact"] is True
    assert result["dry_run"] is False
    assert result["preflight_only"] is False
    assert result["persist_artifact_requested"] is True
    assert result["confirm_phase3_rebuild"] is True
    assert result["metadata"] == {"artifact_persisted": True}


def test_train_ml_signal_cli_uses_auto_training_singleflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class Lease:
        run_id = "manual-run"

        def release(self) -> None:
            calls.append(("release", {}))

    class Store:
        def try_acquire_lease(self, **kwargs: object) -> SimpleNamespace:
            calls.append(("acquire", kwargs))
            return SimpleNamespace(
                acquired=True,
                lease=Lease(),
                reason="acquired",
                recovered_stale_lease=False,
            )

        def heartbeat(self, **kwargs: object) -> None:
            calls.append(("heartbeat", kwargs))

        def record_check(self, **kwargs: object) -> None:
            calls.append(("check", kwargs))

        def start_run(self, **kwargs: object) -> None:
            calls.append(("start", kwargs))

        def finish_check(self, **kwargs: object) -> None:
            calls.append(("finish", kwargs))

        def record_exception(self, **kwargs: object) -> None:
            calls.append(("error", kwargs))

    async def completed_main() -> dict[str, object]:
        return {
            "metadata": {
                "artifact_persisted": True,
                "last_trained_completed_shadow_sample_count": 120,
            },
            "completed_shadow_sample_count": 120,
            "authoritative_trade_sample_count": 8,
        }

    monkeypatch.setattr(train_ml_signal_script, "MODEL_TRAINING_STATE_STORE", Store())
    monkeypatch.setattr(train_ml_signal_script, "_main", completed_main)

    assert train_ml_signal_script.main() == 0
    assert [name for name, _payload in calls] == [
        "acquire",
        "heartbeat",
        "check",
        "start",
        "finish",
        "release",
    ]
    assert calls[0][1]["scheduler_id"] == "local_ml_auto_train"
    assert calls[-2][1]["result"]["trained"] is True


def test_train_ml_signal_cli_refuses_overlapping_training(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = SimpleNamespace(
        try_acquire_lease=lambda **_kwargs: SimpleNamespace(
            acquired=False,
            lease=None,
            reason="lease_held",
            recovered_stale_lease=False,
        )
    )
    monkeypatch.setattr(train_ml_signal_script, "MODEL_TRAINING_STATE_STORE", store)

    assert train_ml_signal_script.main() == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["reason"] == "local_ml_training_already_running"
    assert payload["lease_reason"] == "lease_held"


@pytest.mark.asyncio
async def test_ml_signal_auto_train_waits_for_mature_partition_without_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state_store = ModelTrainingStateStore(tmp_path / "model_training_state.json")
    service = MLSignalService(
        artifact_registry=ModelArtifactRegistry(
            root=tmp_path / "model_artifacts",
            model_id=LOCAL_ML_MODEL_IDS[0],
        ),
        training_state_store=state_store,
    )
    train_calls: list[bool] = []

    async def completed_shadow_sample_count() -> int:
        return 46

    async def quarantine_dirty_training_samples(**_kwargs: object) -> dict[str, object]:
        return {"scanned": 46, "quarantined": 0}

    async def load_rows() -> list[object]:
        return [object()]

    async def load_trade_samples() -> list[dict[str, object]]:
        return []

    service._completed_shadow_sample_count = completed_shadow_sample_count  # type: ignore[method-assign]
    service._current_metadata = lambda: {}  # type: ignore[method-assign]
    service._quarantine_dirty_training_samples = quarantine_dirty_training_samples  # type: ignore[method-assign]
    monkeypatch.setattr("services.ml_training_dataset.load_shadow_training_rows", load_rows)
    monkeypatch.setattr(
        "services.ml_signal_service.shadow_training_quality_report",
        lambda _rows: {"quality_report": {"totals": {"total": 46}}},
    )
    monkeypatch.setattr(
        "services.ml_signal_service.build_training_frame",
        lambda _rows: _multi_horizon_partition_frame(20),
    )
    monkeypatch.setattr(
        "services.ml_training_dataset.load_authoritative_trade_training_samples",
        load_trade_samples,
    )
    monkeypatch.setattr(
        "services.ml_signal_service.train_from_frame",
        lambda _frame, **kwargs: train_calls.append(bool(kwargs["persist_artifact"])),
    )

    result = await service.maybe_auto_train(force=True)
    state = state_store.read()["models"][LOCAL_ML_MODEL_IDS[0]]

    assert result["trained"] is False
    assert result["reason"] == "decision_group_training_partition_immature"
    assert result["train_decision_group_count"] == 4
    assert result["train_sample_count"] == 8
    assert result["purged_training_decision_group_count"] == 12
    assert result["purged_training_sample_count"] == 24
    assert train_calls == []
    assert state["state"] == "skipped"
    assert state["retry_count"] == 0
    assert state["last_result"]["reason"] == result["reason"]
    assert state["last_result"]["train_sample_count"] == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("paper_enabled_sides", [["long"], ["short"], ["long", "short"]])
async def test_ml_signal_auto_train_persists_latest_artifact_even_when_candidate_is_degraded(
    monkeypatch: pytest.MonkeyPatch,
    paper_enabled_sides: list[str],
) -> None:
    service = MLSignalService()
    calls: list[bool] = []
    ensure_load_calls: list[str] = []

    async def completed_shadow_sample_count() -> int:
        return 1300

    async def quarantine_dirty_training_samples(**_kwargs: object) -> dict[str, object]:
        return {"scanned": 1300, "quarantined": 0}

    async def load_rows() -> list[object]:
        return [object()]

    async def load_trade_samples() -> list[dict[str, object]]:
        return []

    def quality_report(_rows: list[object]) -> dict[str, object]:
        return {"quality_report": {"totals": {"total": 1}}}

    def build_frame(_rows: list[object]) -> pd.DataFrame:
        return _training_frame()

    def train_frame(_frame: pd.DataFrame, **kwargs: object) -> dict[str, object]:
        calls.append(bool(kwargs.get("persist_artifact")))
        metadata = _ml_training_metadata(
            artifact_persisted=bool(kwargs["persist_artifact"]),
            ready=False,
        )
        for side in ("long", "short"):
            if side not in paper_enabled_sides:
                metadata["metrics"][f"top_{side}_avg_return_pct"] = -0.20
        return metadata

    service._completed_shadow_sample_count = completed_shadow_sample_count  # type: ignore[method-assign]
    service._current_metadata = lambda: {  # type: ignore[method-assign]
        "sample_count": 1000,
        "last_trained_completed_shadow_sample_count": 1000,
        "trained_at": datetime.now(UTC).isoformat(),
    }
    service._quarantine_dirty_training_samples = quarantine_dirty_training_samples  # type: ignore[method-assign]
    service._ensure_loaded = lambda: ensure_load_calls.append("load")  # type: ignore[method-assign]
    promotion_evidence: list[dict[str, object]] = []

    def promote_candidate(evidence: dict[str, object]) -> SimpleNamespace:
        promotion_evidence.append(evidence)
        return SimpleNamespace(version="candidate-v1")

    service.artifact_registry = SimpleNamespace(
        promote_candidate=promote_candidate,
        transition_current=promote_candidate,
    )
    monkeypatch.setattr("services.ml_training_dataset.load_shadow_training_rows", load_rows)
    monkeypatch.setattr("services.ml_signal_service.shadow_training_quality_report", quality_report)
    monkeypatch.setattr("services.ml_signal_service.build_training_frame", build_frame)
    monkeypatch.setattr("services.ml_signal_service.train_from_frame", train_frame)
    monkeypatch.setattr(
        "services.ml_training_dataset.load_authoritative_trade_training_samples",
        load_trade_samples,
    )

    result = await service.maybe_auto_train(force=True)

    assert calls == [False, True]
    assert ensure_load_calls == ["load"]
    assert result["trained"] is True
    assert result["reason"] == "trained_paper_canary_activated"
    assert result["artifact_persisted"] is True
    assert result["candidate"]["artifact_persisted"] is False
    assert result["candidate_readiness"]["live_ml_ready"] is False
    assert result["candidate_readiness"] == result["readiness"]
    assert result["preflight_candidate_readiness"]["live_ml_ready"] is False
    assert result["live_ml_ready"] is False
    assert result["artifact_activation_stage"] == "canary"
    assert result["paper_canary_authorized"] is True
    assert result["paper_canary"]["eligible_sides"] == paper_enabled_sides
    assert result["champion_comparison"]["comparison_sides"] == paper_enabled_sides
    assert [item["activation_stage"] for item in promotion_evidence] == [
        "shadow",
        "canary",
    ]
    assert promotion_evidence[1]["paper_canary_authorized"] is True
    assert promotion_evidence[1]["live_ml_ready"] is False
    assert promotion_evidence[1]["strategy_blueprint"]["paper_execution_eligible"] is True
    assert promotion_evidence[1]["strategy_blueprint"]["live_execution_permission"] is False
    assert result["readiness_state"] == "degraded"
    reason_codes = {item["code"] for item in result["candidate_readiness"]["blocking_reasons"]}
    assert "long_top_return_lcb_not_positive" in reason_codes
    assert "short_top_return_lcb_not_positive" in reason_codes


def test_cached_dry_run_candidate_is_persisted_without_refitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = {
        "training_run_mode": "dry_run",
        "artifact_persisted": False,
        "quality_report": {"totals": {"total": 12, "included": 12}},
    }
    bundle = {"metadata": metadata, "long_regressor": object()}
    ml_signal_module._TRAINING_CANDIDATE_CACHE[id(metadata)] = (
        bundle,
        metadata,
        "source-sha256:test",
    )
    persisted: list[tuple[dict[str, object], str]] = []

    def persist_bundle(
        cached_bundle: dict[str, object],
        cached_metadata: dict[str, object],
        *,
        source_code_version: str,
    ) -> dict[str, object]:
        assert cached_bundle is bundle
        persisted.append((cached_metadata, source_code_version))
        return cached_metadata

    monkeypatch.setattr(ml_signal_module, "_persist_training_bundle", persist_bundle)

    result = persist_cached_training_candidate(metadata)

    assert result is metadata
    assert persisted == [(metadata, "source-sha256:test")]
    assert metadata["training_run_mode"] == "persist"
    assert metadata["artifact_persisted"] is True
    assert metadata["governance_report"]["artifact_matches_quality"] is True
    assert id(metadata) not in ml_signal_module._TRAINING_CANDIDATE_CACHE


@pytest.mark.parametrize(
    "contract_kind",
    ("data_quality", "evaluation", "selection_policy", "label_availability"),
)
@pytest.mark.asyncio
async def test_ml_signal_retrains_when_training_contract_changes(
    monkeypatch: pytest.MonkeyPatch,
    contract_kind: str,
) -> None:
    service = MLSignalService()
    calls: list[bool] = []

    async def completed_shadow_sample_count() -> int:
        return 1300

    async def quarantine_dirty_training_samples(**_kwargs: object) -> dict[str, object]:
        return {"scanned": 1300, "quarantined": 0}

    async def load_rows() -> list[object]:
        return [object()]

    async def load_trade_samples() -> list[dict[str, object]]:
        return []

    def quality_report(_rows: list[object]) -> dict[str, object]:
        return {"quality_report": {"totals": {"total": 1}}}

    def build_frame(_rows: list[object]) -> pd.DataFrame:
        return _training_frame()

    def train_frame(_frame: pd.DataFrame, **kwargs: object) -> dict[str, object]:
        persist_artifact = bool(kwargs["persist_artifact"])
        calls.append(persist_artifact)
        return _ml_training_metadata(
            artifact_persisted=persist_artifact,
            ready=False,
        )

    stale_metadata = _ml_training_metadata(
        artifact_persisted=True,
        ready=False,
    )
    if contract_kind == "data_quality":
        stale_metadata["quality_report"] = {
            **stale_metadata["quality_report"],
            "data_quality_version": "2026-07-14.separated-profit-supervision.v4",
        }
    elif contract_kind == "selection_policy":
        stale_metadata.pop("shadow_selection_policy")
    elif contract_kind == "label_availability":
        stale_metadata["decision_group_partition"] = {
            **stale_metadata["decision_group_partition"],
            "version": "2026-07-24.chronological-purged-holdout.v1",
        }
    else:
        stale_metadata["horizons"] = [5, 15, 60, 240]
        stale_metadata.pop("primary_prediction_horizon_minutes", None)
        stale_metadata.pop("primary_holdout_horizon_available", None)
        stale_metadata.pop("holdout_horizon_diagnostics", None)
    service._completed_shadow_sample_count = completed_shadow_sample_count  # type: ignore[method-assign]
    service._current_metadata = lambda: stale_metadata  # type: ignore[method-assign]
    service._quarantine_dirty_training_samples = quarantine_dirty_training_samples  # type: ignore[method-assign]
    service._ensure_loaded = lambda: None  # type: ignore[method-assign]
    promotion_evidence: list[dict[str, object]] = []

    def promote_candidate(evidence: dict[str, object]) -> SimpleNamespace:
        promotion_evidence.append(evidence)
        return SimpleNamespace(version="candidate-v1")

    service.artifact_registry = SimpleNamespace(
        promote_candidate=promote_candidate,
        transition_current=promote_candidate,
    )
    monkeypatch.setattr("services.ml_training_dataset.load_shadow_training_rows", load_rows)
    monkeypatch.setattr("services.ml_signal_service.shadow_training_quality_report", quality_report)
    monkeypatch.setattr("services.ml_signal_service.build_training_frame", build_frame)
    monkeypatch.setattr("services.ml_signal_service.train_from_frame", train_frame)
    monkeypatch.setattr(
        "services.ml_training_dataset.load_authoritative_trade_training_samples",
        load_trade_samples,
    )

    result = await service.maybe_auto_train()

    assert calls == [False, True]
    assert result["trained"] is True
    expected_trigger = (
        "training_data_contract_changed"
        if contract_kind in {"data_quality", "selection_policy"}
        else "training_evaluation_contract_changed"
    )
    assert result["training_policy"]["trigger"] == expected_trigger
    assert result["training_policy"]["training_data_contract_stale"] is (
        contract_kind in {"data_quality", "selection_policy"}
    )
    assert result["training_policy"]["training_evaluation_contract_stale"] is (
        contract_kind in {"evaluation", "label_availability"}
    )
    if contract_kind == "evaluation":
        assert (
            "primary_prediction_horizon_contract_stale"
            in result["training_policy"]["training_evaluation_contract_errors"]
        )
    if contract_kind == "label_availability":
        assert (
            "decision_group_partition_contract_stale"
            in result["training_policy"]["training_evaluation_contract_errors"]
        )
    assert len(promotion_evidence) == 2


@pytest.mark.asyncio
async def test_ml_signal_auto_train_does_not_retrain_for_one_new_decision_group(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    service = MLSignalService(
        artifact_registry=ModelArtifactRegistry(
            root=tmp_path / "model_artifacts",
            model_id=LOCAL_ML_MODEL_IDS[0],
        ),
        training_state_store=ModelTrainingStateStore(tmp_path / "training_state.json"),
    )
    metadata = _ml_training_metadata(
        artifact_persisted=True,
        ready=False,
        completed_sample_count=80,
    )
    metadata["last_trained_completed_shadow_decision_group_count"] = 80
    metadata["trained_at"] = datetime.now(UTC).isoformat()

    async def load_rows() -> list[object]:
        return [object()]

    async def load_trade_samples() -> list[dict[str, object]]:
        return []

    async def forbidden_quarantine(**_kwargs: object) -> dict[str, object]:
        raise AssertionError("a single new decision group must not start training")

    async def completed_shadow_sample_count() -> int:
        return 81

    service._completed_shadow_sample_count = completed_shadow_sample_count  # type: ignore[method-assign]
    service._current_metadata = lambda: metadata  # type: ignore[method-assign]
    service._quarantine_dirty_training_samples = forbidden_quarantine  # type: ignore[method-assign]
    monkeypatch.setattr("services.ml_training_dataset.load_shadow_training_rows", load_rows)
    monkeypatch.setattr(
        "services.ml_signal_service.build_training_frame",
        lambda _rows: _training_frame(81),
    )
    monkeypatch.setattr(
        "services.ml_training_dataset.load_authoritative_trade_training_samples",
        load_trade_samples,
    )

    result = await service.maybe_auto_train()

    assert result["trained"] is False
    assert result["reason"] == "not_due"
    assert result["new_decision_group_count"] == 1
    assert result["training_policy"]["trigger"] == "not_due"


@pytest.mark.asyncio
async def test_ml_signal_not_due_uses_lightweight_cursor_without_loading_full_window(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    service = MLSignalService(
        artifact_registry=ModelArtifactRegistry(
            root=tmp_path / "model_artifacts",
            model_id=LOCAL_ML_MODEL_IDS[0],
        ),
        training_state_store=ModelTrainingStateStore(tmp_path / "training_state.json"),
    )
    metadata = _ml_training_metadata(
        artifact_persisted=True,
        ready=False,
        completed_sample_count=80,
    )
    now = datetime.now(UTC).isoformat()
    metadata.update(
        {
            "last_trained_completed_shadow_decision_group_count": 80,
            "last_trained_completed_shadow_raw_decision_group_count": 80,
            "trained_at": now,
            "full_training_probe_at": now,
            "authoritative_trade_training_probe": {
                "available": True,
                "history_row_count": 1,
                "fingerprint": "unchanged-settlement-probe",
            },
        }
    )

    async def completed_shadow_sample_count() -> int:
        return 80

    async def raw_group_count() -> int:
        return 80

    async def forbidden_rows() -> list[object]:
        raise AssertionError("not_due must not load the complete shadow training window")

    async def forbidden_trade_samples() -> list[dict[str, object]]:
        raise AssertionError("not_due must not load authoritative trade samples")

    async def trade_probe() -> dict[str, object]:
        return dict(metadata["authoritative_trade_training_probe"])

    service._completed_shadow_sample_count = completed_shadow_sample_count  # type: ignore[method-assign]
    service._current_metadata = lambda: metadata  # type: ignore[method-assign]
    service._training_cursor_metadata = (  # type: ignore[method-assign]
        lambda current: current
    )
    monkeypatch.setattr(
        "services.ml_signal_service.build_ml_readiness_report",
        lambda _metadata, _influence: {
            "live_ml_ready": False,
            "state": "shadow_ready",
            "metrics": {
                "training_data_version": "same",
                "required_training_data_version": "same",
            },
            "blocking_reasons": [],
        },
    )
    monkeypatch.setattr(
        "services.ml_training_dataset.count_shadow_training_decision_groups",
        raw_group_count,
    )
    monkeypatch.setattr("services.ml_training_dataset.load_shadow_training_rows", forbidden_rows)
    monkeypatch.setattr(
        "services.ml_training_dataset.load_authoritative_trade_training_samples",
        forbidden_trade_samples,
    )
    monkeypatch.setattr(
        ml_training_dataset, "probe_authoritative_trade_training_cursor", trade_probe
    )

    result = await service.maybe_auto_train()

    assert result["trained"] is False
    assert result["reason"] == "not_due"
    assert result["full_training_probe_performed"] is False
    assert result["training_policy"]["full_probe_throttled"] is True


def test_authoritative_trade_cursor_detects_loss_repair_and_is_order_independent() -> None:
    original = [
        {"lifecycle_key": "paper-1", "realized_pnl": -2.0},
        {"lifecycle_key": "paper-2", "realized_pnl": 3.0},
    ]
    cursor = ml_training_dataset.authoritative_trade_training_cursor(original)
    reversed_cursor = ml_training_dataset.authoritative_trade_training_cursor(original[::-1])
    repaired_cursor = ml_training_dataset.authoritative_trade_training_cursor(
        [{**original[0], "realized_pnl": -4.0}, original[1]]
    )
    assert cursor == reversed_cursor
    assert cursor["fingerprint"] != repaired_cursor["fingerprint"]
    assert cursor["sample_count"] == 2


@pytest.mark.asyncio
async def test_new_authoritative_loss_triggers_training_without_new_shadow_groups(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = ModelTrainingStateStore(tmp_path / "state.json")
    service = MLSignalService(
        artifact_registry=ModelArtifactRegistry(
            root=tmp_path / "artifacts", model_id=LOCAL_ML_MODEL_IDS[0]
        ),
        training_state_store=store,
    )
    metadata = _ml_training_metadata(
        artifact_persisted=True, ready=False, completed_sample_count=80
    )
    metadata.update(
        {
            "trained_at": (datetime.now(UTC) - timedelta(hours=7)).isoformat(),
            "full_training_probe_at": datetime.now(UTC).isoformat(),
            "last_trained_completed_shadow_decision_group_count": 80,
            "last_trained_completed_shadow_raw_decision_group_count": 80,
            "authoritative_trade_training_probe": {
                "available": True,
                "history_row_count": 1,
                "fingerprint": "old-probe",
            },
            "authoritative_trade_training_cursor": (
                ml_training_dataset.authoritative_trade_training_cursor(
                    [{"lifecycle_key": "loss-1", "realized_pnl": -2.0}]
                )
            ),
        }
    )
    load_calls = 0

    async def count() -> int:
        return 80

    async def probe() -> dict[str, object]:
        return {"available": True, "history_row_count": 1, "fingerprint": "new-probe"}

    async def rows() -> list[object]:
        return []

    async def trade_samples() -> list[dict[str, object]]:
        nonlocal load_calls
        load_calls += 1
        return [{"lifecycle_key": "loss-1", "realized_pnl": -4.0}]

    async def quarantine() -> dict[str, object]:
        return {"scanned": 0, "quarantined": 0}

    service._current_metadata = lambda: metadata
    service._training_cursor_metadata = lambda current: current
    service._completed_shadow_sample_count = count
    service._quarantine_dirty_training_samples = quarantine
    monkeypatch.setattr(ml_training_dataset, "count_shadow_training_decision_groups", count)
    monkeypatch.setattr(ml_training_dataset, "probe_authoritative_trade_training_cursor", probe)
    monkeypatch.setattr(ml_training_dataset, "load_shadow_training_rows", rows)
    monkeypatch.setattr(
        ml_training_dataset, "load_authoritative_trade_training_samples", trade_samples
    )
    monkeypatch.setattr(ml_signal_module, "build_training_frame", lambda _rows: _training_frame(80))
    monkeypatch.setattr(
        ml_signal_module,
        "shadow_training_quality_report",
        lambda _rows: {"quality_report": {}},
    )
    monkeypatch.setattr(
        ml_signal_module,
        "decision_group_partition",
        lambda _frame: SimpleNamespace(
            report={
                "ready": False,
                "reason": "insufficient_mature_partition",
                **{
                    key: 0
                    for key in (
                        "decision_group_count",
                        "train_sample_count",
                        "train_decision_group_count",
                        "holdout_sample_count",
                        "holdout_decision_group_count",
                        "purged_training_decision_group_count",
                        "purged_training_sample_count",
                        "minimum_train_sample_count",
                        "minimum_train_decision_group_count",
                    )
                },
            }
        ),
    )

    first = await service.maybe_auto_train()
    assert first["training_policy"]["trigger"] == "authoritative_trade_outcomes_changed"
    assert first["training_policy"]["authoritative_trade_training_due"] is True
    assert first["new_decision_group_count"] == 0
    assert first["reason"] == "insufficient_mature_partition"
    assert load_calls == 1

    second = await service.maybe_auto_train()
    assert second["reason"] == "not_due"
    assert second["full_training_probe_performed"] is False
    assert load_calls == 1


@pytest.mark.asyncio
async def test_rejected_challenger_contract_and_cursor_prevent_rapid_retraining(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    current_metadata = _ml_training_metadata(
        artifact_persisted=True,
        ready=False,
        completed_sample_count=1_000,
    )
    current_metadata["quality_report"] = {
        **current_metadata["quality_report"],
        "data_quality_version": "old-contract",
    }
    current_metadata["last_trained_completed_shadow_decision_group_count"] = 1_000
    current_metadata["trained_at"] = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    challenger_metadata = _ml_training_metadata(
        artifact_persisted=True,
        ready=False,
        completed_sample_count=2_000,
    )
    challenger_metadata["last_trained_completed_shadow_decision_group_count"] = 2_000
    challenger_metadata["trained_at"] = (datetime.now(UTC) - timedelta(minutes=47)).isoformat()
    challenger = ResolvedModelArtifact(
        model_id=LOCAL_ML_MODEL_IDS[0],
        version="challenger-v1",
        model_path=tmp_path / "model.joblib",
        metadata_path=tmp_path / "metadata.json",
        manifest_path=tmp_path / "manifest.json",
        sha256="a" * 64,
        manifest=challenger_metadata,
        pointer_role="challenger",
        pointer_path=tmp_path / "challenger.json",
    )
    service = MLSignalService(
        artifact_registry=SimpleNamespace(
            model_root=tmp_path / "model_artifacts",
            resolve_challenger=lambda load_bundle=False: challenger,
        ),
        training_state_store=ModelTrainingStateStore(tmp_path / "training_state.json"),
    )

    async def completed_shadow_sample_count() -> int:
        return 2_050

    async def load_rows() -> list[object]:
        return [object()]

    async def load_trade_samples() -> list[dict[str, object]]:
        return []

    async def forbidden_quarantine(**_kwargs: object) -> dict[str, object]:
        raise AssertionError("recent rejected challenger must suppress rapid retraining")

    service._completed_shadow_sample_count = completed_shadow_sample_count  # type: ignore[method-assign]
    service._current_metadata = lambda: current_metadata  # type: ignore[method-assign]
    service._quarantine_dirty_training_samples = forbidden_quarantine  # type: ignore[method-assign]
    monkeypatch.setattr("services.ml_training_dataset.load_shadow_training_rows", load_rows)
    monkeypatch.setattr(
        "services.ml_signal_service.build_training_frame",
        lambda _rows: _training_frame(2_050),
    )
    monkeypatch.setattr(
        "services.ml_training_dataset.load_authoritative_trade_training_samples",
        load_trade_samples,
    )

    result = await service.maybe_auto_train()

    assert result["trained"] is False
    assert result["reason"] == "not_due"
    assert result["new_decision_group_count"] == 50
    assert result["training_policy"]["training_data_contract_stale"] is False
    # The absolute floor of 50 groups wins over one percent here.
    assert result["training_policy"]["effective_batch_decision_group_threshold"] == 50
    assert result["training_policy"]["minimum_retraining_interval_elapsed"] is False


def test_champion_comparison_rejects_stale_evaluation_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = _ml_training_metadata(
        artifact_persisted=True,
        ready=False,
        completed_sample_count=1_000,
    )
    metadata["horizons"] = [5, 15, 60, 240]
    metadata.pop("primary_prediction_horizon_minutes", None)
    metadata.pop("primary_holdout_horizon_available", None)
    metadata.pop("holdout_horizon_diagnostics", None)
    artifact = ResolvedModelArtifact(
        model_id=LOCAL_ML_MODEL_IDS[0],
        version="stale-champion-v1",
        model_path=tmp_path / "model.joblib",
        metadata_path=tmp_path / "metadata.json",
        manifest_path=tmp_path / "manifest.json",
        sha256="a" * 64,
        manifest=metadata,
        pointer_role="current",
        pointer_path=tmp_path / "current.json",
    )
    monkeypatch.setattr(
        ml_signal_module,
        "local_ml_artifact_compatibility_errors",
        lambda *_args, **_kwargs: [],
    )

    champion, stage, errors = ml_signal_module._champion_comparison_inputs(artifact)

    assert champion is None
    assert stage is None
    assert "primary_prediction_horizon_contract_stale" in errors
    assert "primary_holdout_horizon_evidence_missing" in errors


def test_authoritative_trade_return_evidence_prefers_profit_training_target() -> None:
    sample = _authoritative_trade_sample()
    task = sample["profit_supervision"]["tasks"][AUTHORITATIVE_REALIZED_RETURN_TASK]
    task[PROFIT_TRAINING_TARGET] = -1.7

    evidence = ml_signal_module._authoritative_trade_return_evidence([sample])

    assert evidence["sides"]["long"]["avg_return_pct"] == -1.7


def test_authoritative_trade_return_evidence_rejects_old_realized_return_field() -> None:
    sample = _authoritative_trade_sample()
    task = sample["profit_supervision"]["tasks"][AUTHORITATIVE_REALIZED_RETURN_TASK]
    task.pop(PROFIT_TRAINING_TARGET, None)
    task["realized_net_return_pct"] = 99.0

    evidence = ml_signal_module._authoritative_trade_return_evidence([sample])

    assert evidence["sides"]["long"]["count"] == 0


@pytest.mark.asyncio
async def test_ml_signal_auto_train_promotes_ready_candidate_only_after_dry_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = MLSignalService()
    calls: list[bool] = []
    ensure_load_calls: list[str] = []

    async def completed_shadow_sample_count() -> int:
        return 1300

    async def quarantine_dirty_training_samples(**_kwargs: object) -> dict[str, object]:
        return {"scanned": 1300, "quarantined": 0}

    async def load_rows() -> list[object]:
        return [object()]

    async def load_trade_samples() -> list[dict[str, object]]:
        return []

    def quality_report(_rows: list[object]) -> dict[str, object]:
        return {"quality_report": {"totals": {"total": 1}}}

    def build_frame(_rows: list[object]) -> pd.DataFrame:
        return _training_frame()

    def train_frame(_frame: pd.DataFrame, **kwargs: object) -> dict[str, object]:
        persist_artifact = bool(kwargs["persist_artifact"])
        calls.append(persist_artifact)
        return _ml_training_metadata(
            artifact_persisted=persist_artifact,
            ready=True,
        )

    service._completed_shadow_sample_count = completed_shadow_sample_count  # type: ignore[method-assign]
    service._current_metadata = lambda: {  # type: ignore[method-assign]
        "sample_count": 1000,
        "last_trained_completed_shadow_sample_count": 1000,
        "trained_at": datetime.now(UTC).isoformat(),
    }
    service._quarantine_dirty_training_samples = quarantine_dirty_training_samples  # type: ignore[method-assign]
    service._ensure_loaded = lambda: ensure_load_calls.append("load")  # type: ignore[method-assign]
    promotion_evidence: list[dict[str, object]] = []

    def promote_candidate(evidence: dict[str, object]) -> SimpleNamespace:
        promotion_evidence.append(evidence)
        return SimpleNamespace(version="candidate-v1")

    service.artifact_registry = SimpleNamespace(
        promote_candidate=promote_candidate,
        transition_current=promote_candidate,
    )
    monkeypatch.setattr("services.ml_training_dataset.load_shadow_training_rows", load_rows)
    monkeypatch.setattr("services.ml_signal_service.shadow_training_quality_report", quality_report)
    monkeypatch.setattr("services.ml_signal_service.build_training_frame", build_frame)
    monkeypatch.setattr("services.ml_signal_service.train_from_frame", train_frame)
    monkeypatch.setattr(
        "services.ml_training_dataset.load_authoritative_trade_training_samples",
        load_trade_samples,
    )

    result = await service.maybe_auto_train(force=True)

    assert calls == [False, True]
    assert ensure_load_calls == ["load"]
    assert result["trained"] is True
    assert result["reason"] == "trained_active_activated"
    assert result["artifact_persisted"] is True
    assert result["candidate"]["artifact_persisted"] is False
    assert result["candidate_readiness"]["live_ml_ready"] is True
    assert result["candidate_readiness"] == result["readiness"]
    assert "preflight_candidate_readiness" in result
    assert result["live_ml_ready"] is True
    assert result["artifact_activation_stage"] == "active"
    assert result["live_enabled_sides"] == ["long", "short"]
    assert [item["activation_stage"] for item in promotion_evidence] == [
        "shadow",
        "canary",
        "active",
    ]
    assert promotion_evidence[2]["live_ml_ready"] is True
    assert promotion_evidence[2]["live_enabled_sides"] == ["long", "short"]


def test_shadow_training_selection_includes_clean_missed_trade_opportunities() -> None:
    recent_hold_rows = [_shadow_row(10_000 - idx) for idx in range(20)]
    trade_rows = [
        _shadow_row(
            1_000 - idx,
            action="long" if idx % 2 == 0 else "short",
            best_action="long" if idx % 2 == 0 else "short",
        )
        for idx in range(8)
    ]
    missed_rows = [
        _shadow_row(500 - idx, best_action="long" if idx % 2 == 0 else "short", missed=True)
        for idx in range(10)
    ]

    selected = select_shadow_training_rows(
        [*recent_hold_rows, *trade_rows, *missed_rows],
    )

    selected_ids = [row.id for row in selected]
    non_hold_count = sum(row.decision_action in {"long", "short"} for row in selected)
    missed_count = sum(bool(row.missed_opportunity) for row in selected)
    best_trade_count = sum(row.best_action in {"long", "short"} for row in selected)
    assert len(selected) == 38
    assert len(set(selected_ids)) == len(selected_ids)
    assert non_hold_count == 8
    assert missed_count == 10
    assert best_trade_count == 18
    assert all(row.id in selected_ids for row in recent_hold_rows)


def test_ml_training_window_evaluator_bootstraps_runtime_before_db_import() -> None:
    source = Path(ml_window_eval.__file__).read_text(encoding="utf-8")

    assert source.index("load_runtime_env_files(project_root=ROOT)") < source.index(
        "from db.session import get_read_session_ctx"
    )


def test_ml_training_window_evaluator_exposes_extended_diagnostic_variants() -> None:
    names = [variant.name for variant in ml_window_eval.extended_variants()]
    assert "diagnostic_decision_equals_best" in names
    assert "diagnostic_decision_not_equals_best" in names
    assert "diagnostic_horizon_60" in names
    assert "diagnostic_decision_equals_best_short" in names

    rows = [
        _shadow_row(1, action="long", best_action="long"),
        _shadow_row(2, action="short", best_action="long"),
        _shadow_row(3, action="short", best_action="short"),
    ]
    selectors = {variant.name: variant.selector for variant in ml_window_eval.extended_variants()}

    matched = selectors["diagnostic_decision_equals_best"](rows, 10)
    mismatched = selectors["diagnostic_decision_not_equals_best"](rows, 10)
    matched_short = selectors["diagnostic_decision_equals_best_short"](rows, 10)

    assert {row.id for row in matched} == {1, 3}
    assert {row.id for row in mismatched} == {2}
    assert [row.id for row in matched_short] == [3]


def test_shadow_training_selection_keeps_clean_holds_independent_of_confidence() -> None:
    noisy_holds = [
        _shadow_row(20_000 - idx, action="hold", best_action="hold", confidence=0.01)
        for idx in range(30)
    ]
    clean_trade_rows = [
        _shadow_row(
            1_000 - idx,
            action="long" if idx % 2 == 0 else "short",
            best_action="long" if idx % 2 == 0 else "short",
            confidence=0.78,
        )
        for idx in range(12)
    ]
    clean_missed_rows = [
        _shadow_row(
            500 - idx,
            action="hold",
            best_action="long" if idx % 2 == 0 else "short",
            missed=True,
            confidence=0.66,
        )
        for idx in range(12)
    ]

    selected = select_shadow_training_rows(
        [*noisy_holds, *clean_trade_rows, *clean_missed_rows],
    )

    noisy_selected = [row for row in selected if row.decision_confidence < 0.05]
    non_hold_count = sum(row.decision_action in {"long", "short"} for row in selected)
    best_trade_count = sum(row.best_action in {"long", "short"} for row in selected)
    assert len(selected) == 54
    assert len(noisy_selected) == 30
    assert non_hold_count == 12
    assert best_trade_count == 24


def test_shadow_training_selection_includes_low_confidence_missed_hold_opportunities() -> None:
    base_time = datetime(2026, 6, 23, 12, 0, tzinfo=UTC)
    noisy_missed_holds = [
        _shadow_row(
            30_000 - idx,
            action="hold",
            best_action="long" if idx % 2 == 0 else "short",
            missed=True,
            confidence=0.01,
            created_at=base_time - timedelta(hours=2, minutes=idx),
        )
        for idx in range(40)
    ]
    clean_trade_rows = [
        _shadow_row(
            2_000 - idx,
            action="long" if idx % 2 == 0 else "short",
            best_action="long" if idx % 2 == 0 else "short",
            confidence=0.82,
            created_at=base_time - timedelta(minutes=idx),
        )
        for idx in range(8)
    ]

    selected = select_shadow_training_rows(
        [*noisy_missed_holds, *clean_trade_rows],
    )

    assert len(selected) == 48
    assert sum(row.decision_action in {"long", "short"} for row in selected) == 8
    assert sum(row.decision_action == "hold" and row.missed_opportunity for row in selected) == 40
    assert sum(row.best_action in {"long", "short"} for row in selected) == len(selected)


def test_shadow_training_selection_includes_non_opportunity_holds() -> None:
    noisy_holds = [
        _shadow_row(40_000 - idx, action="hold", best_action="hold", confidence=0.01)
        for idx in range(40)
    ]
    clean_missed_rows = [
        _shadow_row(
            3_000 - idx,
            action="hold",
            best_action="long" if idx % 2 == 0 else "short",
            missed=True,
            confidence=0.72,
        )
        for idx in range(12)
    ]

    selected = select_shadow_training_rows([*noisy_holds, *clean_missed_rows])

    assert len(selected) == 52
    assert sum(row.missed_opportunity for row in selected) == 12
    assert {row.id for row in noisy_holds} <= {row.id for row in selected}


def test_shadow_training_membership_is_invariant_to_future_opportunity_labels() -> None:
    rows = [
        _shadow_row(1, action="hold", best_action="hold", missed=False),
        _shadow_row(2, action="hold", best_action="long", missed=True),
        _shadow_row(3, action="short", best_action="short"),
    ]
    selected_ids = {row.id for row in select_shadow_training_rows(rows)}
    for row in rows:
        row.best_action = "hold"
        row.missed_opportunity = False
    assert {row.id for row in select_shadow_training_rows(rows)} == selected_ids == {1, 2, 3}


def test_shadow_training_selection_keeps_complete_clean_opportunity_history() -> None:
    base_time = datetime(2026, 6, 23, 12, 0, tzinfo=UTC)
    recent_missed_rows = [
        _shadow_row(
            30_000 - idx,
            action="hold",
            best_action="long" if idx % 2 == 0 else "short",
            missed=True,
            confidence=0.01,
            created_at=base_time - timedelta(minutes=idx),
        )
        for idx in range(40)
    ]
    directional_rows = [
        _shadow_row(
            20_000 - idx,
            action="long" if idx % 2 == 0 else "short",
            best_action="long" if idx % 2 == 0 else "short",
            confidence=0.82,
            created_at=base_time - timedelta(hours=1, minutes=idx),
        )
        for idx in range(20)
    ]
    older_missed_rows = [
        _shadow_row(
            10_000 - idx,
            action="hold",
            best_action="long" if idx % 2 == 0 else "short",
            missed=True,
            confidence=0.01,
            created_at=base_time - timedelta(hours=2, minutes=idx),
        )
        for idx in range(40)
    ]

    selected = select_shadow_training_rows(
        [*recent_missed_rows, *directional_rows, *older_missed_rows],
    )

    assert len(selected) == 100
    assert sum(row.decision_action in {"long", "short"} for row in selected) == 20
    assert sum(row.decision_action == "hold" and row.missed_opportunity for row in selected) == 80
    assert all(row.missed_opportunity for row in selected[:40])


def test_train_from_frame_reports_training_window_composition() -> None:
    frame = _training_frame(120)
    frame["decision_action"] = ["hold", "long", "short"] * 40
    frame["best_action"] = ["short", "long", "short"] * 40
    frame["data_quality_status"] = ["downweighted", "included", "included"] * 40
    frame["sample_weight"] = [0.25, 1.0, 1.0] * 40

    metadata = train_from_frame(
        frame,
        completed_sample_count=120,
        persist_artifact=False,
    )

    composition = metadata["training_window_composition"]
    assert composition["sample_count"] == 60
    assert composition["decision_action_counts"] == {"hold": 20, "long": 20, "short": 20}
    assert composition["best_action_counts"] == {"short": 40, "long": 20}
    assert composition["data_quality_status_counts"] == {"included": 40, "downweighted": 20}
    replay = metadata["replay_weight_manifest"]
    assert replay["outcome_emphasis"] is False
    assert replay["return_weighting"] == replay["probability_weighting"]
    assert replay["raw_weight_total"] == pytest.approx(20 * 0.25 + 40)
    assert composition["effective_weight_ratio"] == pytest.approx(
        replay["final_weight_total"] / 60,
        abs=1e-4,
    )
    assert "top_long_tail_loss_rate" in metadata["metrics"]
    assert "top_short_tail_loss_rate" in metadata["metrics"]
    assert metadata["objective_name"] == RETURN_OBJECTIVE_NAME
    assert metadata["objective_version"] == RETURN_OBJECTIVE_VERSION
    assert metadata["label_version"] == RETURN_LABEL_VERSION
    assert metadata["prediction_distribution"]["lower_bound"] == ("tree_prediction_lower_hinge")
    assert metadata["prediction_distribution"]["uncertainty_source"] == ("tree_leaf_total_variance")
    assert "expected_return_calibration" not in metadata
    assert "top_long_return_lcb_pct" in metadata["metrics"]
    assert "top_short_profit_factor" in metadata["metrics"]
    replay_holdout = metadata["strategy_replay_holdout"]
    assert replay_holdout["sample_count"] == metadata["test_count"]
    assert replay_holdout["decision_group_count"] == metadata["test_decision_group_count"]
    assert replay_holdout["shadow_source_id_ranges"]


def test_return_training_weights_do_not_depend_on_previous_action_or_outcome() -> None:
    frame = _training_frame(80)
    baseline, _ = ml_signal_module._apply_training_replay_weights(frame)
    changed = frame.copy()
    changed["decision_action"] = "hold"
    changed["best_action"] = "short"
    changed["decision_confidence"] = 0.99
    changed["long_tail_loss"] = 1
    changed["short_tail_loss"] = 1
    changed["long_return_pct"] = 0.01
    changed["long_execution_cost_pct"] = 0.5

    natural, manifest = ml_signal_module._apply_training_replay_weights(changed)
    emphasized, research = ml_signal_module._apply_training_replay_weights(
        changed,
        outcome_emphasis=True,
    )

    np.testing.assert_allclose(natural["sample_weight"], baseline["sample_weight"])
    np.testing.assert_allclose(natural["sample_weight"], natural["probability_sample_weight"])
    assert manifest["outcome_emphasis"] is False
    assert research["outcome_emphasis"] is True
    assert (emphasized["sample_weight"] > natural["sample_weight"]).all()


def test_train_from_frame_counts_only_rows_used_for_fitting() -> None:
    metadata = train_from_frame(_training_frame(80), persist_artifact=False)

    assert metadata["sample_count"] == 40
    assert metadata["training_shadow_sample_count"] == 40
    assert metadata["test_count"] == 40
    assert "train_count" not in metadata
    assert metadata["training_window_composition"]["sample_count"] == 40
    assert metadata["decision_group_partition"]["ready"] is True
    assert metadata["training_distribution_profile"]["scope"] == "fitted_training_partition_only"
    assert metadata["training_distribution_profile"]["features"]["long_return_pct"]["count"] == 40


def test_recent_drift_detects_reversal_hidden_by_full_window() -> None:
    frame = _training_frame(1000)
    frame["horizon_minutes"] = 240
    frame["label_timestamp"] = pd.date_range("2026-11-12", periods=1000, freq="5min", tz="UTC")
    frame["returns_20"] = 0.0
    old = ml_signal_module._training_distribution_profile(frame)
    frame.loc[frame.index[-40:], "returns_20"] = 1.0

    full = ml_signal_module._training_distribution_drift(
        ml_signal_module._training_distribution_profile(frame),
        old,
    )
    recent = ml_signal_module._recent_training_distribution_profile(frame)
    drift = ml_signal_module._training_distribution_drift(recent, old)

    assert full["detected"] is False
    assert recent["ready"] is True
    assert recent["sample_count"] == 48
    assert drift["detected"] is True
    changed = frame.copy()
    changed.loc[changed.index[:-48], "returns_20"] = -1000.0
    assert ml_signal_module._recent_training_distribution_profile(changed) == recent


def test_recent_drift_requires_mature_primary_horizon_evidence() -> None:
    frame = _training_frame(10)
    frame["horizon_minutes"] = 240
    result = ml_signal_module._recent_training_distribution_profile(frame)
    assert result["ready"] is False
    assert result["features"] == {}
    assert ml_signal_module._recent_training_distribution_profile(pd.DataFrame())["ready"] is False


def test_capped_or_shrinking_training_window_counts_new_settled_groups() -> None:
    frame = _training_frame(80)
    checkpoint = pd.Timestamp(frame.iloc[59]["label_timestamp"]).to_pydatetime()
    assert (
        ml_signal_module._new_training_decision_groups(
            frame,
            previous_count=80,
            trained_at=checkpoint,
        )
        == 20
    )
    frame.loc[frame.index[-10:], "decision_group"] = frame.iloc[-11]["decision_group"]
    assert (
        ml_signal_module._new_training_decision_groups(
            frame,
            previous_count=80,
            trained_at=checkpoint,
        )
        == 10
    )


def test_quality_report_separates_missed_opportunity_downweight_from_contamination() -> None:
    report = quality_report(
        {
            "shadow": [
                {
                    "data_quality_status": "downweighted",
                    "sample_weight": 0.25,
                    "quality_reasons": [
                        "hold_missed_opportunity_downweighted",
                        "very_low_decision_confidence",
                    ],
                },
                {
                    "data_quality_status": "downweighted",
                    "sample_weight": 0.25,
                    "quality_reasons": ["wide_spread_feature"],
                },
            ]
        }
    )

    totals = report["totals"]
    assert totals["downweighted"] == 2
    assert totals["benign_downweighted"] == 1
    assert totals["contamination_downweighted"] == 1


def test_ml_readiness_dirty_ratio_ignores_benign_missed_opportunity_downweights() -> None:
    metadata = _with_return_objective(
        {
            "version": "2026-07-03T00:00:00+00:00",
            "trained_at": "2026-07-03T00:00:00+00:00",
            "sample_count": 1000,
            "test_count": 250,
            "quality_report": {
                "data_quality_version": DATA_QUALITY_VERSION,
                "totals": {
                    "total": 1000,
                    "included": 600,
                    "downweighted": 400,
                    "benign_downweighted": 395,
                    "contamination_downweighted": 5,
                    "excluded": 0,
                },
            },
            "metrics": {
                "long_auc": 0.7,
                "short_auc": 0.7,
                "long_pr_auc": 0.7,
                "short_pr_auc": 0.7,
                "long_accuracy": 0.7,
                "short_accuracy": 0.7,
                "top_long_avg_return_pct": 0.2,
                "bottom_long_avg_return_pct": -0.1,
                "top_long_tail_loss_rate": 0.22,
                "bottom_long_tail_loss_rate": 0.31,
                "top_short_avg_return_pct": 0.2,
                "bottom_short_avg_return_pct": -0.1,
                "top_short_tail_loss_rate": 0.28,
                "bottom_short_tail_loss_rate": 0.35,
                "top_long_win_rate": 0.7,
                "bottom_long_win_rate": 0.3,
                "top_short_win_rate": 0.7,
                "bottom_short_win_rate": 0.3,
            },
        }
    )

    readiness = build_ml_readiness_report(metadata, {"enabled": True})

    assert readiness["metrics"]["dirty_sample_ratio"] == 0.005
    assert readiness["metrics"]["benign_downweighted_sample_count"] == 395
    assert readiness["metrics"]["contamination_downweighted_sample_count"] == 5
    assert readiness["metrics"]["top_short_tail_loss_rate"] == 0.28
    assert "dirty_sample_ratio_high" not in {item["code"] for item in readiness["blocking_reasons"]}


def test_ml_readiness_allows_low_win_rate_high_fee_after_return() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    metrics = metadata["metrics"]
    assert isinstance(metrics, dict)
    for side in ("long", "short"):
        metrics[f"{side}_auc"] = 0.20
        metrics[f"{side}_pr_auc"] = 0.20
        metrics[f"{side}_accuracy"] = 0.35
        metrics[f"top_{side}_win_rate"] = 0.35
        metrics[f"bottom_{side}_win_rate"] = 0.70
        metrics[f"top_{side}_avg_return_pct"] = 0.75
        metrics[f"bottom_{side}_avg_return_pct"] = -0.10
        metrics[f"top_{side}_return_lcb_pct"] = 0.30
        metrics[f"top_{side}_profit_factor"] = 2.15
        metrics[f"top_{side}_tail_loss_rate"] = 0.05
        metrics[f"bottom_{side}_tail_loss_rate"] = 0.10

    readiness = build_ml_readiness_report(metadata, {"enabled": True})

    assert readiness["state"] == "ready"
    assert readiness["live_ml_ready"] is True
    assert readiness["blocking_reasons"] == []


@pytest.mark.parametrize("scope", ["missing", "holdout", "walk_forward", "fold"])
def test_good_rankings_cannot_promote_missing_or_losing_positive_entry_cohort(scope: str) -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    if scope == "missing":
        metadata.pop("entry_return_evaluation")
    else:
        report = {
            "holdout": metadata["entry_return_evaluation"],
            "walk_forward": metadata["walk_forward_report"]["entry_return_evaluation"],
            "fold": metadata["walk_forward_report"]["folds"][0]["entry_return_evaluation"],
        }[scope]
        report["sides"]["long"].update(
            {
                "avg_return_pct": -0.1,
                "profit_factor": 0.5,
                "promotion_math_ready": False,
            }
        )
    readiness = build_ml_readiness_report(metadata, {"enabled": True})
    assert "long" not in readiness["live_enabled_sides"]
    assert "long_positive_entry_return_evidence_not_ready" in {
        item["code"] for item in readiness["side_blocking_reasons"]["long"]
    }
    assert readiness["live_ml_ready"] is (scope != "missing")


@pytest.mark.parametrize("scope", ["holdout", "walk_forward", "fold"])
@pytest.mark.parametrize("policy", [None, "legacy-tree-mean-only"])
def test_readiness_rejects_other_scoring_policies_despite_good_returns(scope, policy) -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    report = {
        "holdout": metadata["entry_return_evaluation"],
        "walk_forward": metadata["walk_forward_report"]["entry_return_evaluation"],
        "fold": metadata["walk_forward_report"]["folds"][0]["entry_return_evaluation"],
    }[scope]
    report["prediction_score_policy_version"] = policy
    readiness = build_ml_readiness_report(metadata, {"enabled": True})
    assert readiness["live_ml_ready"] is False
    for side in ("long", "short"):
        assert f"{side}_positive_entry_return_evidence_not_ready" in {
            item["code"] for item in readiness["side_blocking_reasons"][side]
        }


def test_ml_readiness_blocks_artifact_without_native_market_fact_contract() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    metadata.pop("market_fact_contract")

    readiness = build_ml_readiness_report(metadata, {"enabled": True})
    codes = {item["code"] for item in readiness["blocking_reasons"]}

    assert readiness["state"] == "degraded"
    assert readiness["live_ml_ready"] is False
    assert "artifact_market_fact_contract_missing_or_stale" in codes


def test_ml_readiness_blocks_old_artifact_without_partition_contract() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    metadata.pop("decision_group_partition")

    readiness = build_ml_readiness_report(metadata, {"enabled": True})
    codes = {item["code"] for item in readiness["blocking_reasons"]}

    assert readiness["state"] == "degraded"
    assert readiness["live_ml_ready"] is False
    assert "artifact_decision_group_partition_invalid" in codes


def test_ml_readiness_blocks_artifact_with_market_fact_contract_violation() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    contract = metadata["market_fact_contract"]
    assert isinstance(contract, dict)
    contract["status"] = "quarantined"
    contract["violation_count"] = 71

    readiness = build_ml_readiness_report(metadata, {"enabled": True})
    codes = {item["code"] for item in readiness["blocking_reasons"]}

    assert readiness["state"] == "degraded"
    assert readiness["live_ml_ready"] is False
    assert "artifact_market_fact_contract_violated" in codes


def test_ml_readiness_blocks_high_win_rate_negative_fee_after_return() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    metrics = metadata["metrics"]
    assert isinstance(metrics, dict)
    for side in ("long", "short"):
        metrics[f"{side}_auc"] = 0.95
        metrics[f"{side}_pr_auc"] = 0.95
        metrics[f"{side}_accuracy"] = 0.80
        metrics[f"top_{side}_win_rate"] = 0.80
        metrics[f"bottom_{side}_win_rate"] = 0.40
        metrics[f"top_{side}_avg_return_pct"] = -0.32
        metrics[f"bottom_{side}_avg_return_pct"] = -0.10
        metrics[f"top_{side}_return_lcb_pct"] = -0.60
        metrics[f"top_{side}_profit_factor"] = 0.20
        metrics[f"top_{side}_tail_loss_rate"] = 0.20
        metrics[f"bottom_{side}_tail_loss_rate"] = 0.10

    readiness = build_ml_readiness_report(metadata, {"enabled": True})
    codes = {item["code"] for item in readiness["blocking_reasons"]}

    assert readiness["state"] == "degraded"
    assert readiness["live_ml_ready"] is False
    assert "long_top_return_lcb_not_positive" in codes
    assert "short_top_profit_factor_not_above_one" in codes


def test_ml_readiness_separates_paper_bootstrap_from_live_profit_gate() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=False)

    readiness = build_ml_readiness_report(metadata, {"enabled": False})

    assert readiness["live_ml_ready"] is False
    assert readiness["paper_canary"]["authorized"] is True
    assert readiness["paper_canary"]["execution_scope"] == "paper_only"
    assert readiness["paper_canary"]["production_permission"] is False
    assert set(readiness["paper_canary"]["eligible_sides"]) == {"long", "short"}


def test_ml_signal_predict_uses_direct_regressor_not_win_probability_calibration() -> None:
    metadata = _with_return_objective(
        {
            "version": datetime.now(UTC).isoformat(),
            "trained_at": datetime.now(UTC).isoformat(),
            "sample_count": 1200,
            "test_count": 240,
            "quality_report": {
                "data_quality_version": DATA_QUALITY_VERSION,
                "totals": {"total": 1200, "included": 1200, "downweighted": 0, "excluded": 0},
            },
            "metrics": {
                "long_auc": 0.7,
                "short_auc": 0.7,
                "long_pr_auc": 0.7,
                "short_pr_auc": 0.7,
                "long_accuracy": 0.7,
                "short_accuracy": 0.7,
                "top_long_avg_return_pct": 0.2,
                "bottom_long_avg_return_pct": -0.1,
                "top_short_avg_return_pct": 0.2,
                "bottom_short_avg_return_pct": -0.1,
                "top_long_win_rate": 0.7,
                "bottom_long_win_rate": 0.3,
                "top_short_win_rate": 0.7,
                "bottom_short_win_rate": 0.3,
            },
            "expected_return_calibration": {
                "long": {"win_avg_return_pct": 1.0, "non_win_avg_return_pct": -0.5},
                "short": {"win_avg_return_pct": 0.8, "non_win_avg_return_pct": -0.4},
            },
        }
    )
    service = MLSignalService()
    service._bundle = {
        "metadata": metadata,
        "long_classifier": _Classifier(0.8),
        "short_classifier": _Classifier(0.2),
        "long_regressor": _Regressor(-9.0),
        "short_regressor": _Regressor(9.0),
        "long_cost_regressor": _Regressor(0.08),
        "short_cost_regressor": _Regressor(0.08),
        "feature_keys": FEATURE_KEYS,
    }
    service._ensure_loaded = lambda: None  # type: ignore[method-assign]

    prediction = service.predict({"current_price": 100.0, "spread_pct": 0.01}, horizons=(30,))
    primary = prediction["predictions"][0]
    distributions = primary["return_distribution_contract"]

    assert primary["best_side"] == "short"
    assert distributions["long"]["raw_expected_return_pct"] == pytest.approx(-9.0)
    assert distributions["short"]["raw_expected_return_pct"] == pytest.approx(9.0)


def test_ml_signal_predict_selects_side_by_fee_after_return() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    service = MLSignalService()
    service._bundle = {
        "metadata": metadata,
        "long_classifier": _Classifier(0.7),
        "short_classifier": _Classifier(0.7),
        "long_tail_classifier": _Classifier(0.0),
        "short_tail_classifier": _Classifier(0.0),
        "long_regressor": _Regressor(0.50),
        "short_regressor": _Regressor(0.30),
        "long_cost_regressor": _Regressor(0.60),
        "short_cost_regressor": _Regressor(0.05),
        "feature_keys": FEATURE_KEYS,
    }
    service._ensure_loaded = lambda: None  # type: ignore[method-assign]

    prediction = service.predict(
        {"current_price": 100.0, "spread_pct": 0.01},
        horizons=(30,),
    )
    primary = prediction["predictions"][0]

    assert primary["return_distribution_contract"]["long"][
        "raw_expected_return_pct"
    ] == pytest.approx(0.50)
    assert primary["best_side"] == "short"
    assert primary["multitask_prediction"]["long"]["expected_net_return_pct"] == pytest.approx(
        -0.10
    )
    assert primary["multitask_prediction"]["short"]["expected_net_return_pct"] == pytest.approx(
        0.25
    )
    assert primary["fee_after_side_selection"]["return_semantics"] == (
        "risk_adjusted_net_after_counterfactual_execution_cost"
    )


def test_ml_signal_predict_penalizes_excess_tail_loss_probability() -> None:
    metadata = _with_return_objective(
        {
            "version": datetime.now(UTC).isoformat(),
            "trained_at": datetime.now(UTC).isoformat(),
            "sample_count": 1200,
            "test_count": 240,
            "quality_report": {
                "data_quality_version": DATA_QUALITY_VERSION,
                "totals": {"total": 1200, "included": 1200, "downweighted": 0, "excluded": 0},
            },
            "metrics": {
                "long_auc": 0.7,
                "short_auc": 0.7,
                "long_pr_auc": 0.7,
                "short_pr_auc": 0.7,
                "long_accuracy": 0.7,
                "short_accuracy": 0.7,
                "top_long_avg_return_pct": 0.2,
                "bottom_long_avg_return_pct": -0.1,
                "top_short_avg_return_pct": 0.2,
                "bottom_short_avg_return_pct": -0.1,
                "top_long_win_rate": 0.7,
                "bottom_long_win_rate": 0.3,
                "top_short_win_rate": 0.7,
                "bottom_short_win_rate": 0.3,
            },
            "expected_return_calibration": {
                "long": {
                    "win_avg_return_pct": 0.7,
                    "non_win_avg_return_pct": -0.3,
                    "tail_loss_rate": 0.10,
                    "tail_loss_avg_return_pct": -2.0,
                },
                "short": {
                    "win_avg_return_pct": 0.7,
                    "non_win_avg_return_pct": -0.3,
                    "tail_loss_rate": 0.10,
                    "tail_loss_avg_return_pct": -2.0,
                },
            },
            "tail_loss_scale_pct": {"long": 0.18, "short": 0.18},
        }
    )
    service = MLSignalService()
    service._bundle = {
        "metadata": metadata,
        "long_classifier": _Classifier(0.6),
        "short_classifier": _Classifier(0.6),
        "long_tail_classifier": _Classifier(0.10),
        "short_tail_classifier": _Classifier(0.55),
        "long_regressor": _Regressor(0.3),
        "short_regressor": _Regressor(0.3),
        "long_cost_regressor": _Regressor(0.08),
        "short_cost_regressor": _Regressor(0.08),
        "feature_keys": FEATURE_KEYS,
    }
    service._ensure_loaded = lambda: None  # type: ignore[method-assign]

    prediction = service.predict({"current_price": 100.0, "spread_pct": 0.01}, horizons=(30,))
    primary = prediction["predictions"][0]
    distributions = primary["return_distribution_contract"]

    assert primary["best_side"] == "long"
    assert distributions["long"]["raw_expected_return_pct"] == pytest.approx(0.3)
    assert distributions["short"]["raw_expected_return_pct"] == pytest.approx(0.3)
    assert distributions["long"]["objective_expected_return_pct"] == pytest.approx(0.279)
    assert distributions["short"]["objective_expected_return_pct"] == pytest.approx(0.198)
    assert distributions["short"]["tail_loss_probability"] == pytest.approx(0.55)
    assert distributions["long"]["tail_loss_probability"] == pytest.approx(0.10)


@pytest.mark.asyncio
async def test_load_shadow_training_rows_combines_recent_trade_and_best_action_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await _use_temp_db(monkeypatch, tmp_path)
    base_time = datetime(2026, 6, 28, 3, 0, tzinfo=UTC)
    recent_holds = [
        _db_shadow_row(10_000 + idx, base_time - timedelta(minutes=idx)) for idx in range(40)
    ]
    decision_trade_rows = [
        _db_shadow_row(
            1_000 + idx,
            base_time - timedelta(hours=2, minutes=idx),
            action="long" if idx % 2 == 0 else "short",
            best_action="long" if idx % 2 == 0 else "short",
        )
        for idx in range(8)
    ]
    best_trade_rows = [
        _db_shadow_row(
            500 + idx,
            base_time - timedelta(hours=3, minutes=idx),
            best_action="long" if idx % 2 == 0 else "short",
        )
        for idx in range(14)
    ]
    excluded_rows = [
        _db_shadow_row(90, base_time, action="long", status="pending"),
        _db_shadow_row(91, base_time, best_action="short", short_return_pct=None),
    ]
    async with get_session_ctx() as session:
        session.add_all([*recent_holds, *decision_trade_rows, *best_trade_rows, *excluded_rows])

    try:
        selected = await load_shadow_training_rows()
    finally:
        await close_db()

    selected_ids = {row.id for row in selected}
    assert len(selected) == 62
    assert all(not isinstance(row, ShadowBacktest) for row in selected)
    assert 90 not in selected_ids
    assert 91 not in selected_ids
    assert sum(row.decision_action in {"long", "short"} for row in selected) == 8
    assert sum(row.decision_action == "hold" and row.missed_opportunity for row in selected) == 14
    assert sum(row.best_action in {"long", "short"} for row in selected) == 22
    assert sum(row.id >= 10_000 for row in selected) == 40


@pytest.mark.asyncio
async def test_load_shadow_training_rows_pulls_deeper_best_trade_pool(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await _use_temp_db(monkeypatch, tmp_path)
    base_time = datetime(2026, 6, 28, 3, 0, tzinfo=UTC)
    recent_holds = [
        _db_shadow_row(20_000 + idx, base_time - timedelta(minutes=idx)) for idx in range(80)
    ]
    deeper_best_trade_rows = [
        _db_shadow_row(
            2_000 + idx,
            base_time - timedelta(hours=2, minutes=idx),
            action="long" if idx % 2 == 0 else "short",
            best_action="long" if idx % 2 == 0 else "short",
        )
        for idx in range(25)
    ]
    async with get_session_ctx() as session:
        session.add_all([*recent_holds, *deeper_best_trade_rows])

    try:
        selected = await load_shadow_training_rows()
    finally:
        await close_db()

    assert len(selected) == 105
    assert sum(row.decision_action in {"long", "short"} for row in selected) == 25
    assert sum(row.id >= 20_000 for row in selected) == 80


@pytest.mark.asyncio
async def test_load_shadow_training_rows_sql_stratifies_capped_decision_groups(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await _use_temp_db(monkeypatch, tmp_path)
    base_time = datetime(2026, 6, 28, 3, 0, tzinfo=UTC)
    monkeypatch.setattr(
        ml_training_dataset,
        "load_training_data_start",
        lambda: base_time - timedelta(days=1),
    )
    monkeypatch.setattr(
        ml_training_dataset,
        "LOCAL_ML_TRAINING_MAX_DECISION_GROUPS",
        3,
    )
    rows = [
        _db_shadow_row(60_000 + index, base_time - timedelta(minutes=index)) for index in range(7)
    ]
    rows[1].decision_id = rows[0].decision_id
    rows[1].horizon_minutes = 15
    rows[1].feature_snapshot["training_label_contract"] = _clean_training_label_contract(
        rows[1].id,
        rows[1].due_at,
        decision_id=int(rows[1].decision_id or 0),
        horizon_minutes=15,
        long_return_pct=float(rows[1].long_return_pct or 0.0),
        short_return_pct=float(rows[1].short_return_pct or 0.0),
        best_action=str(rows[1].best_action or "hold"),
    )
    stale_label = _db_shadow_row(60_007, base_time - timedelta(minutes=7))
    stale_label.label_version = "stale-shadow-label"
    unsupported_horizon = _db_shadow_row(60_008, base_time - timedelta(minutes=8))
    unsupported_horizon.horizon_minutes = 30
    unsupported_horizon.feature_snapshot["training_label_contract"] = (
        _clean_training_label_contract(
            unsupported_horizon.id,
            unsupported_horizon.due_at,
            decision_id=int(unsupported_horizon.decision_id or 0),
            horizon_minutes=30,
            long_return_pct=float(unsupported_horizon.long_return_pct or 0.0),
            short_return_pct=float(unsupported_horizon.short_return_pct or 0.0),
            best_action=str(unsupported_horizon.best_action or "hold"),
        )
    )
    rows.extend((stale_label, unsupported_horizon))
    async with get_session_ctx() as session:
        session.add_all(rows)

    try:
        selected = await load_shadow_training_rows()
    finally:
        await close_db()

    assert {row.id for row in selected} == {60_000, 60_001, 60_003, 60_006}


@pytest.mark.asyncio
async def test_training_budget_excludes_history_only_rows_before_sampling(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await _use_temp_db(monkeypatch, tmp_path)
    base_time = datetime(2026, 6, 28, 3, 0, tzinfo=UTC)
    monkeypatch.setattr(
        ml_training_dataset,
        "load_training_data_start",
        lambda: base_time - timedelta(days=1),
    )
    monkeypatch.setattr(ml_training_dataset, "LOCAL_ML_TRAINING_MAX_DECISION_GROUPS", 2)
    rows = [
        _db_shadow_row(80_000 + index, base_time - timedelta(minutes=index)) for index in range(5)
    ]
    for index in (0, 2, 4):
        rows[index].feature_snapshot["historical_market_path_only"] = True
    async with get_session_ctx() as session:
        session.add_all(rows)
    try:
        selected = await load_shadow_training_rows()
    finally:
        await close_db()
    assert {row.id for row in selected} == {80_001, 80_003}


@pytest.mark.asyncio
async def test_current_crypto_universe_is_applied_before_training_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await _use_temp_db(monkeypatch, tmp_path)
    base_time = datetime(2026, 6, 28, 3, 0, tzinfo=UTC)
    monkeypatch.setattr(ml_training_dataset, "LOCAL_ML_TRAINING_MAX_DECISION_GROUPS", 2)
    rows = [_db_shadow_row(81_000 + i, base_time - timedelta(minutes=i)) for i in range(4)]
    for row, symbol in zip(rows, ("SOXL/USDT", "BTC/USDT", "SOXL/USDT", "ETH/USDT"), strict=True):
        row.symbol = symbol

    def crypto_universe() -> tuple:
        return (ShadowBacktest.symbol.in_(("BTC/USDT", "ETH/USDT")),)

    monkeypatch.setattr(ml_training_dataset, "crypto_shadow_candidate_filters", crypto_universe)
    async with get_session_ctx() as session:
        session.add_all(rows)
    try:
        selected = await load_shadow_training_rows()
    finally:
        await close_db()
    assert {row.id for row in selected} == {81_001, 81_003}


@pytest.mark.asyncio
async def test_load_shadow_training_rows_projects_only_training_and_quality_features(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await _use_temp_db(monkeypatch, tmp_path)
    created_at = datetime(2026, 6, 28, 3, 0, tzinfo=UTC)
    row = _db_shadow_row(
        77,
        created_at,
        action="long",
        best_action="long",
    )
    row.feature_snapshot = {
        "current_price": 100.0,
        "spread_pct": 0.01,
        "round_trip_fee_pct": 0.08,
        "funding_rate": 0.0,
        "funding_interval_minutes": 480.0,
        "feature_timestamp": created_at.isoformat(),
        "market_data_quality": {"code": ""},
        "training_market_fact_contract": _clean_training_market_fact_contract(row.due_at),
        "training_label_contract": _clean_training_label_contract(
            77,
            row.due_at,
            decision_id=row.decision_id,
            horizon_minutes=row.horizon_minutes,
            long_return_pct=float(row.long_return_pct or 0.0),
            short_return_pct=float(row.short_return_pct or 0.0),
            best_action=str(row.best_action or "hold"),
        ),
        "unused_llm_context": {"transcript": "x" * 100_000},
    }
    seal_synthetic_feature_availability(row.feature_snapshot, decision_at=created_at)
    async with get_session_ctx() as session:
        session.add(row)

    try:
        selected = await load_shadow_training_rows()
        async with get_session_ctx() as session:
            compact = await session.get(ShadowBacktest, 77)
            assert compact is not None
            assert compact.training_feature_snapshot_version == TRAINING_FEATURE_SNAPSHOT_VERSION
            assert compact.training_feature_snapshot["market_data_quality"] == {"code": ""}
            assert "unused_llm_context" not in compact.training_feature_snapshot
    finally:
        await close_db()

    assert len(selected) == 1
    snapshot = selected[0].feature_snapshot
    assert snapshot["current_price"] == 100.0
    assert snapshot["spread_pct"] == 0.01
    assert snapshot["feature_timestamp"] == created_at.isoformat()
    assert snapshot["market_data_quality"] == {"code": ""}
    assert "unused_llm_context" not in snapshot


def test_ml_signal_quality_report_excludes_shadow_future_leakage() -> None:
    row = SimpleNamespace(
        symbol="BTC/USDT",
        analysis_type="market",
        decision_action="long",
        decision_confidence=0.72,
        horizon_minutes=30,
        feature_snapshot={
            "current_price": 100.0,
            "spread_pct": 0.01,
            "feature_timestamp": datetime(2026, 6, 23, 1, 5, tzinfo=UTC).isoformat(),
        },
        long_return_pct=0.2,
        short_return_pct=-0.1,
        best_action="long",
        missed_opportunity=False,
        due_at=datetime(2026, 6, 23, 1, 0, tzinfo=UTC),
    )

    report = shadow_training_quality_report([row])["quality_report"]

    assert report["totals"]["excluded"] == 1
    assert report["top_reasons"][0]["reason"] == "shadow:future_leakage"


def test_ml_signal_status_exposes_learning_only_readiness_reasons() -> None:
    service = _service_with_metadata(
        {
            "version": "2026-06-18T00:00:00+00:00",
            "trained_at": "2026-06-18T00:00:00+00:00",
            "sample_count": 260,
            "test_count": 65,
            "quality_report": {
                "data_quality_version": "2026-06-19.v1",
                "totals": {"total": 260, "included": 260, "downweighted": 0, "excluded": 0},
            },
            "metrics": {
                "long_auc": 1.0,
                "short_auc": 1.0,
                "long_accuracy": 1.0,
                "short_accuracy": 1.0,
                "top_long_avg_return_pct": 0.08,
                "bottom_long_avg_return_pct": -0.27,
                "top_short_avg_return_pct": 0.06,
                "bottom_short_avg_return_pct": -0.24,
                "top_long_win_rate": 1.0,
                "bottom_long_win_rate": 0.0,
                "top_short_win_rate": 1.0,
                "bottom_short_win_rate": 0.0,
            },
        }
    )

    status = service.status()

    reason_codes = {item["code"] for item in status["readiness"]["blocking_reasons"]}
    assert status["readiness_state"] == "degraded"
    assert status["live_ml_ready"] is False
    assert status["readiness"]["metrics"]["dirty_sample_ratio"] == 0.0
    assert status["readiness"]["metrics"]["training_data_version"] == "2026-06-19.v1"
    assert status["readiness"]["metrics"]["required_training_data_version"] == DATA_QUALITY_VERSION
    assert "sample_count_below_threshold" not in reason_codes
    assert "test_count_below_threshold" not in reason_codes
    assert "long_pr_auc_missing" not in reason_codes
    assert "short_pr_auc_missing" not in reason_codes
    assert "training_data_version_stale" in reason_codes
    assert "model_stale" not in reason_codes
    next_conditions = status["readiness"]["next_training_conditions"]
    assert next_conditions["trigger"] == (
        "new_authoritative_cost_complete_sample_or_data_contract_change"
    )
    assert next_conditions["trigger"].startswith("new_authoritative_cost_complete_sample")


def test_ml_signal_readiness_surfaces_fee_after_profit_bucket_diagnostics() -> None:
    metadata = _with_return_objective(
        {
            "version": datetime.now(UTC).isoformat(),
            "trained_at": datetime.now(UTC).isoformat(),
            "sample_count": 1200,
            "test_count": 240,
            "quality_report": {
                "data_quality_version": DATA_QUALITY_VERSION,
                "totals": {"total": 1200, "included": 1200, "downweighted": 0, "excluded": 0},
            },
            "metrics": {
                "long_auc": 0.61,
                "short_auc": 0.61,
                "long_pr_auc": 0.60,
                "short_pr_auc": 0.60,
                "long_accuracy": 0.60,
                "short_accuracy": 0.60,
                "top_long_avg_return_pct": -0.14,
                "bottom_long_avg_return_pct": -0.02,
                "top_long_win_rate": 0.42,
                "bottom_long_win_rate": 0.51,
                "top_long_tail_loss_rate": 0.18,
                "bottom_long_tail_loss_rate": 0.07,
                "top_short_avg_return_pct": 0.18,
                "bottom_short_avg_return_pct": -0.03,
                "top_short_win_rate": 0.70,
                "bottom_short_win_rate": 0.42,
                "top_short_tail_loss_rate": 0.04,
                "bottom_short_tail_loss_rate": 0.09,
            },
            "score_bucket_diagnostics": {
                "long": {
                    "top": {
                        "count": 48,
                        "tail_loss_rate": 0.18,
                        "action_counts": {"long": 48},
                        "top_quality_reasons": [{"reason": "fee_drag", "count": 9}],
                    },
                    "bottom": {
                        "count": 48,
                        "tail_loss_rate": 0.07,
                        "action_counts": {"short": 48},
                    },
                }
            },
        }
    )

    readiness = build_ml_readiness_report(metadata, {"enabled": True})
    long_diag = readiness["profit_quality_diagnostics"]["long"]

    assert readiness["live_ml_ready"] is True
    assert long_diag["training_target"] == "fee_after_realized_return_quality"
    assert long_diag["top_avg_return_pct"] == -0.14
    assert long_diag["top_bottom_return_spread_pct"] == -0.12
    assert "top_score_bucket_not_better_than_bottom" in long_diag["diagnosis"]
    assert "top_score_tail_loss_worse_than_bottom" in long_diag["diagnosis"]
    assert long_diag["top_bucket"]["top_quality_reasons"][0]["reason"] == "fee_drag"
    assert readiness["metrics"]["top_long_bottom_return_spread_pct"] == -0.12


def test_ml_signal_status_marks_ready_only_when_all_readiness_metrics_pass() -> None:
    service = _service_with_metadata(
        {
            "version": datetime.now(UTC).isoformat(),
            "trained_at": datetime.now(UTC).isoformat(),
            "sample_count": 1200,
            "test_count": 240,
            "quality_report": {
                "data_quality_version": DATA_QUALITY_VERSION,
                "totals": {"total": 1200, "included": 1200, "downweighted": 0, "excluded": 0},
            },
            "metrics": {
                "long_auc": 0.61,
                "short_auc": 0.62,
                "long_pr_auc": 0.58,
                "short_pr_auc": 0.57,
                "long_accuracy": 0.58,
                "short_accuracy": 0.59,
                "top_long_avg_return_pct": 0.16,
                "bottom_long_avg_return_pct": -0.03,
                "top_short_avg_return_pct": 0.15,
                "bottom_short_avg_return_pct": -0.02,
                "top_long_win_rate": 0.72,
                "bottom_long_win_rate": 0.41,
                "top_short_win_rate": 0.70,
                "bottom_short_win_rate": 0.42,
            },
        }
    )

    status = service.status()

    assert status["status"] == "ready"
    assert status["readiness_state"] == "ready"
    assert status["live_ml_ready"] is True
    assert status["readiness"]["blocking_reasons"] == []
    assert status["readiness"]["metrics"]["long_pr_auc"] == 0.58


def test_live_activation_auto_degrades_when_training_fingerprint_is_invalid() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    metadata["training_data_sha256"] = "invalid"
    service = _service_with_metadata(metadata)

    status = service.status()
    codes = {item["code"] for item in status["readiness"]["blocking_reasons"]}

    assert status["live_ml_ready"] is False
    assert status["influence_policy"]["enabled"] is False
    assert "artifact_training_data_sha256_missing_or_invalid" in codes
    assert "artifact_current_readiness_revalidation_failed" in codes


def test_rules_trade_profit_factor_does_not_gate_model_readiness() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    long_evidence = metadata["authoritative_trade_return_evidence"]["sides"]["long"]
    long_evidence["profit_factor"] = None
    long_evidence["promotion_math_ready"] = False
    service = _service_with_metadata(metadata)

    status = service.status()
    long_codes = {item["code"] for item in status["readiness"]["side_blocking_reasons"]["long"]}

    assert status["readiness_state"] == "ready"
    assert status["readiness"]["live_enabled_sides"] == ["long", "short"]
    assert status["influence_policy"]["long"]["enabled"] is True
    assert status["influence_policy"]["short"]["enabled"] is True
    assert "long_authoritative_profit_factor_undefined" not in long_codes


def test_symbol_removal_instability_blocks_that_prediction_side() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    metadata["leave_one_symbol_out_report"]["long"]["stable"] = False
    service = _service_with_metadata(metadata)
    service._bundle.update(
        {
            "long_classifier": _Classifier(0.84),
            "short_classifier": _Classifier(0.20),
            "long_tail_classifier": _Classifier(0.10),
            "short_tail_classifier": _Classifier(0.10),
            "long_regressor": _Regressor(0.24),
            "short_regressor": _Regressor(0.02),
            "long_cost_regressor": _Regressor(0.08),
            "short_cost_regressor": _Regressor(0.08),
        }
    )

    prediction = service.predict(
        {"current_price": 100.0, "atr_14": 1.0},
        horizons=(10,),
    )
    long_codes = {item["code"] for item in prediction["readiness"]["side_blocking_reasons"]["long"]}

    assert prediction["readiness"]["live_enabled_sides"] == ["short"]
    assert prediction["predictions"][0]["best_side"] == "long"
    assert prediction["live_ml_ready"] is True
    assert prediction["prediction_eligible"] is False
    assert prediction["influence_policy"]["long"]["enabled"] is False
    assert "long_leave_one_symbol_out_stability_failed" in long_codes


def test_ml_signal_status_allows_directional_partial_live_influence() -> None:
    service = _service_with_metadata(
        {
            "version": datetime.now(UTC).isoformat(),
            "trained_at": datetime.now(UTC).isoformat(),
            "sample_count": 1200,
            "test_count": 240,
            "quality_report": {
                "data_quality_version": DATA_QUALITY_VERSION,
                "totals": {"total": 1200, "included": 1200, "downweighted": 0, "excluded": 0},
            },
            "metrics": {
                "long_auc": 0.64,
                "short_auc": 0.55,
                "long_pr_auc": 0.61,
                "short_pr_auc": 0.42,
                "long_accuracy": 0.62,
                "short_accuracy": 0.51,
                "top_long_avg_return_pct": 0.22,
                "bottom_long_avg_return_pct": -0.03,
                "top_short_avg_return_pct": -0.08,
                "bottom_short_avg_return_pct": -0.02,
                "top_long_win_rate": 0.75,
                "bottom_long_win_rate": 0.38,
                "top_short_win_rate": 0.42,
                "bottom_short_win_rate": 0.51,
            },
        }
    )

    status = service.status()

    assert status["readiness_state"] == "partial_ready"
    assert status["status"] == "ready"
    assert status["live_ml_ready"] is True
    assert status["readiness"]["live_enabled_sides"] == ["long"]
    assert status["readiness"]["blocking_reasons"] == []
    short_codes = {item["code"] for item in status["readiness"]["side_blocking_reasons"]["short"]}
    assert "short_pr_auc_below_threshold" not in short_codes
    assert "short_top_return_not_above_bottom" in short_codes


def test_ml_signal_predict_uses_enabled_side_when_other_side_is_degraded() -> None:
    metadata = {
        "version": datetime.now(UTC).isoformat(),
        "trained_at": datetime.now(UTC).isoformat(),
        "sample_count": 1200,
        "test_count": 240,
        "quality_report": {
            "data_quality_version": DATA_QUALITY_VERSION,
            "totals": {"total": 1200, "included": 1200, "downweighted": 0, "excluded": 0},
        },
        "metrics": {
            "long_auc": 0.64,
            "short_auc": 0.55,
            "long_pr_auc": 0.61,
            "short_pr_auc": 0.42,
            "long_accuracy": 0.62,
            "short_accuracy": 0.51,
            "top_long_avg_return_pct": 0.22,
            "bottom_long_avg_return_pct": -0.03,
            "top_short_avg_return_pct": -0.08,
            "bottom_short_avg_return_pct": -0.02,
            "top_long_win_rate": 0.75,
            "bottom_long_win_rate": 0.38,
            "top_short_win_rate": 0.42,
            "bottom_short_win_rate": 0.51,
        },
    }
    service = _service_with_metadata(metadata)
    service._bundle.update(
        {
            "long_classifier": _Classifier(0.84),
            "short_classifier": _Classifier(0.20),
            "long_tail_classifier": _Classifier(0.10),
            "short_tail_classifier": _Classifier(0.10),
            "long_regressor": _Regressor(0.24),
            "short_regressor": _Regressor(0.02),
            "long_cost_regressor": _Regressor(0.08),
            "short_cost_regressor": _Regressor(0.08),
        }
    )

    prediction = service.predict({"current_price": 100.0, "atr_14": 1.0}, horizons=(10,))

    assert prediction["readiness_state"] == "partial_ready"
    assert prediction["live_ml_ready"] is True
    assert prediction["predictions"][0]["best_side"] == "long"
    assert prediction["predictions"][0]["ml_prediction_eligible"] is True
    assert prediction["predictions"][0]["profit_signal"] is True


def test_ml_signal_predict_emits_complete_paper_multitask_contract() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=False)
    service = _service_with_metadata(metadata)
    service._bundle.update(
        {
            "long_classifier": _Classifier(0.75),
            "short_classifier": _Classifier(0.35),
            "long_tail_classifier": _Classifier(0.12),
            "short_tail_classifier": _Classifier(0.22),
            "long_regressor": _Regressor(0.30, tree_predictions=(0.10, 0.30, 0.50)),
            "short_regressor": _Regressor(0.12, tree_predictions=(-0.05, 0.12, 0.28)),
            "long_cost_regressor": _Regressor(0.08, tree_predictions=(0.06, 0.08, 0.10)),
            "short_cost_regressor": _Regressor(0.09, tree_predictions=(0.07, 0.09, 0.11)),
            "long_mfe_regressor": _Regressor(0.62),
            "long_mae_regressor": _Regressor(0.21),
            "short_mfe_regressor": _Regressor(0.35),
            "short_mae_regressor": _Regressor(0.44),
        }
    )

    prediction = service.predict(
        {"symbol": "BTC/USDT", "current_price": 100.0, "atr_14": 1.0},
        horizons=(15,),
    )

    primary = prediction["predictions"][0]
    long_task = primary["multitask_prediction"]["long"]
    assert prediction["route_mode"] == "paper_analysis"
    assert prediction["paper_ml_ready"] is True
    assert prediction["production_permission"] is False
    assert prediction["prediction_quality"]["contract_complete"] is True
    assert prediction["prediction_score_policy_version"] == PREDICTION_SCORE_POLICY_VERSION
    assert prediction["prediction_quality"]["paper_eligible"] is True
    assert prediction["prediction_quality"]["production_eligible"] is False
    assert prediction["prediction_quality"]["anomalous"] is False
    assert primary["paper_prediction_eligible"] is True
    assert long_task["expected_net_return_pct"] == pytest.approx(0.22)
    assert long_task["return_q10"] <= long_task["return_q50"] <= long_task["return_q90"]
    assert long_task["loss_probability"] == pytest.approx(0.25)
    assert long_task["tail_loss_probability"] == pytest.approx(0.12)
    assert long_task["expected_execution_cost_pct"] == pytest.approx(0.08)
    assert long_task["expected_mfe_pct"] == pytest.approx(0.62)
    assert long_task["expected_mae_pct"] == pytest.approx(0.21)
    assert long_task["prediction_horizon"] == 15
    assert long_task["model_version"]
    assert long_task["calibration_version"]


def test_ml_signal_predict_blocks_lower_quantile_above_point_without_clamping() -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    service = _service_with_metadata(metadata)
    service._bundle.update(
        {
            "long_classifier": _Classifier(0.8),
            "short_classifier": _Classifier(0.2),
            "long_tail_classifier": _Classifier(0.1),
            "short_tail_classifier": _Classifier(0.1),
            "long_regressor": _Regressor(
                0.46,
                tree_predictions=(0.496, 0.51),
            ),
            "short_regressor": _Regressor(
                0.2,
                tree_predictions=(0.22, 0.23),
            ),
            "long_cost_regressor": _Regressor(0.08),
            "short_cost_regressor": _Regressor(0.08),
        }
    )

    prediction = service.predict(
        {"symbol": "ICP/USDT", "current_price": 5.0, "atr_14": 0.2},
        horizons=(30,),
    )
    primary = prediction["predictions"][0]
    long_distribution = primary["return_distribution_contract"]["long"]

    assert long_distribution["raw_expected_return_pct"] == pytest.approx(0.46)
    assert long_distribution["lower_quantile_return_pct"] == pytest.approx(0.496)
    assert long_distribution["production_eligible"] is False
    assert "lower_quantile_above_raw_expected" in long_distribution["blockers"]
    assert prediction["live_ml_ready"] is True
    assert prediction["prediction_eligible"] is False
    assert prediction["prediction_quality"]["contract_complete"] is False
    assert prediction["prediction_quality"]["paper_eligible"] is False
    assert prediction["prediction_quality"]["anomalous"] is True
    assert prediction["prediction_quality"]["production_eligible"] is False


@pytest.mark.parametrize("costs", [(0.08, 0.09), (0.6, 0.05), (-0.3, 0.4)])
def test_strategy_replay_batch_matches_single_prediction_contract(
    costs: tuple[float, float],
) -> None:
    metadata = _ml_training_metadata(artifact_persisted=True, ready=True)
    service = _service_with_metadata(metadata)
    service._bundle.update(
        {
            "long_classifier": _Classifier(0.8),
            "short_classifier": _Classifier(0.2),
            "long_tail_classifier": _Classifier(0.1),
            "short_tail_classifier": _Classifier(0.1),
            "long_regressor": _Regressor(0.46, tree_predictions=(0.31, 0.61)),
            "short_regressor": _Regressor(0.2, tree_predictions=(0.1, 0.3)),
            "long_cost_regressor": _Regressor(
                costs[0],
                tree_predictions=(costs[0] - 0.04, costs[0] + 0.04),
            ),
            "short_cost_regressor": _Regressor(
                costs[1],
                tree_predictions=(costs[1] - 0.04, costs[1] + 0.04),
            ),
        }
    )
    features = {"symbol": "BTC/USDT", "current_price": 100.0, "atr_14": 1.0}

    single = service.predict(features, horizons=(10,))
    batch = service.predict_strategy_replay_batch(
        [features],
        horizon_minutes=10,
    )[0]

    assert batch["model_version"] == single["model_version"]
    assert batch["prediction_score_policy_version"] == single["prediction_score_policy_version"]
    assert batch["predictions"][0]["best_side"] == single["predictions"][0]["best_side"]
    assert (
        batch["predictions"][0]["return_distribution_contract"]
        == single["predictions"][0]["return_distribution_contract"]
    )
    assert (
        batch["predictions"][0]["actual_trade_calibration_ready"]
        == single["predictions"][0]["actual_trade_calibration_ready"]
    )
    assert (
        batch["predictions"][0]["fee_after_side_selection"]
        == single["predictions"][0]["fee_after_side_selection"]
    )


def test_ml_signal_predict_blocks_profit_signal_until_readiness_allows_live_influence() -> None:
    stale_quality_metadata = {
        "version": datetime.now(UTC).isoformat(),
        "trained_at": datetime.now(UTC).isoformat(),
        "sample_count": 1200,
        "test_count": 240,
        "quality_report": {
            "data_quality_version": "2026-06-19.v1",
            "totals": {"total": 1200, "included": 1200, "downweighted": 0, "excluded": 0},
        },
        "metrics": {
            "long_auc": 0.64,
            "short_auc": 0.62,
            "long_pr_auc": 0.61,
            "short_pr_auc": 0.59,
            "long_accuracy": 0.62,
            "short_accuracy": 0.60,
            "top_long_avg_return_pct": 0.22,
            "bottom_long_avg_return_pct": -0.03,
            "top_short_avg_return_pct": 0.18,
            "bottom_short_avg_return_pct": -0.02,
            "top_long_win_rate": 0.75,
            "bottom_long_win_rate": 0.38,
            "top_short_win_rate": 0.72,
            "bottom_short_win_rate": 0.40,
        },
    }
    service = _service_with_metadata(stale_quality_metadata)
    service._bundle.update(
        {
            "long_classifier": _Classifier(0.82),
            "short_classifier": _Classifier(0.24),
            "long_regressor": _Regressor(0.24),
            "short_regressor": _Regressor(0.02),
            "long_cost_regressor": _Regressor(0.08),
            "short_cost_regressor": _Regressor(0.08),
        }
    )

    prediction = service.predict({"current_price": 100.0, "atr_14": 1.0}, horizons=(10,))

    assert prediction["readiness_state"] == "degraded"
    assert prediction["live_ml_ready"] is False
    assert prediction["influence_policy"]["enabled"] is False
    assert prediction["prediction_eligible"] is False
    assert prediction["profit_signal"] is False
    assert prediction["predictions"][0]["ml_prediction_eligible"] is False
    assert prediction["predictions"][0]["profit_signal"] is False


@pytest.mark.asyncio
async def test_load_shadow_training_rows_scopes_budget_to_requested_horizons(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await _use_temp_db(monkeypatch, tmp_path)
    base_time = datetime(2026, 6, 28, 3, 0, tzinfo=UTC)
    primary = SHADOW_LABEL_HORIZONS_MINUTES[-1]
    rows = [_db_shadow_row(20_000 + idx, base_time - timedelta(minutes=idx)) for idx in range(3)]
    for offset, row in enumerate(rows):
        if offset >= 2:
            row.horizon_minutes = SHADOW_LABEL_HORIZONS_MINUTES[0]
            continue
        row.horizon_minutes = primary
        due_at = row.due_at
        row.feature_snapshot["training_label_contract"] = _clean_training_label_contract(
            row.id,
            due_at,
            decision_id=row.decision_id,
            horizon_minutes=primary,
            long_return_pct=float(row.long_return_pct or 0.0),
            short_return_pct=float(row.short_return_pct or 0.0),
            best_action=str(row.best_action or "hold"),
        )
    async with get_session_ctx() as session:
        session.add_all(rows)

    try:
        selected = await load_shadow_training_rows(horizons=(primary,))
    finally:
        await close_db()

    assert {row.horizon_minutes for row in selected} == {primary}
    assert len(selected) == 2
