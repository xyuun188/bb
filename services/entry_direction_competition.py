"""Execution-scoped long-vs-short gross market opportunity competition."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

from services.entry_signal_extraction import (
    first_tool_payload,
    mark_duplicate_paper_server_prediction,
    same_paper_server_prediction,
    server_model_artifact_version,
    signal_available,
    signal_loss_probability,
    signal_paper_eligibility,
    signal_production_eligibility,
    signal_return_distribution,
    signal_return_distribution_eligibility,
)
from services.execution_cost_model import funding_cost_estimate
from services.ml_prediction_contract import ENTRY_COHORT_VERSION, PREDICTION_SCORE_POLICY_VERSION
from services.model_strategy_blueprint import model_strategy_side_authorization
from services.paper_prediction_horizon import select_paper_horizon_cohort


def _safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _weight(value: Any) -> float:
    parsed = _safe_float(value, 1.0)
    return parsed if parsed is not None and parsed > 0.0 else 1.0


def _weighted_mean(values: list[tuple[float, float]]) -> float | None:
    total_weight = sum(weight for _, weight in values)
    if total_weight <= 0.0:
        return None
    return sum(value * weight for value, weight in values) / total_weight


def _paper_quant_weights(strategy_mode: dict[str, Any] | None) -> dict[str, float]:
    strategy = _safe_dict(strategy_mode)
    if str(strategy.get("execution_mode") or "").lower() != "paper":
        return {}
    report = _safe_dict(strategy.get("continuous_model_weights"))
    if report.get("applied") is not True:
        return {}
    rows = _safe_dict(report.get("quant_source_weights"))
    return {
        name: _weight(_safe_dict(row).get("effective_multiplier"))
        for name, row in rows.items()
        if name in {"local_ml", "server_profit", "timeseries", "sentiment"}
    }


def _execution_scope(strategy_mode: dict[str, Any] | None) -> str:
    mode = str(_safe_dict(strategy_mode).get("execution_mode") or "live").lower()
    return "paper" if mode == "paper" else "live"


def _authorized_prediction_horizon(
    ml_signal_context: dict[str, Any] | None,
    local_ai_tools_context: dict[str, Any] | None,
) -> tuple[float | None, str]:
    signal = _safe_dict(ml_signal_context)
    primary_horizon = _safe_float(signal.get("primary_horizon_minutes"))
    if primary_horizon is not None and primary_horizon > 0.0:
        return primary_horizon, "local_ml_primary_horizon"

    predictions = _safe_list(signal.get("predictions"))
    primary = _safe_dict(predictions[0] if predictions else {})
    prediction_horizon = _safe_float(primary.get("horizon_minutes"))
    if prediction_horizon is None:
        contract = _safe_dict(primary.get("return_distribution_contract"))
        prediction_horizon = _safe_float(
            _safe_dict(contract.get("long")).get("horizon_minutes")
        )
    if prediction_horizon is not None and prediction_horizon > 0.0:
        return prediction_horizon, "local_ml_primary_prediction"

    shared = _safe_dict(
        _safe_dict(local_ai_tools_context).get("shared_prediction_horizon")
    )
    shared_horizon = _safe_float(shared.get("horizon_minutes"))
    if shared_horizon is not None and shared_horizon > 0.0:
        return shared_horizon, str(shared.get("source") or "local_ai_tools_shared_horizon")
    return None, "unavailable"


def _side_summary(values: list[dict[str, Any]]) -> dict[str, Any]:
    eligible_objective = [
        (
            float(
                item.get(
                    "funding_adjusted_objective_expected_return_pct",
                    item["objective_expected_return_pct"],
                )
            ),
            _weight(item.get("continuous_weight_multiplier")),
        )
        for item in values
        if item.get("decision_eligible") is True
        and _safe_float(
            item.get(
                "funding_adjusted_objective_expected_return_pct",
                item.get("objective_expected_return_pct"),
            )
        )
    ]
    eligible_raw = [
        (
            float(
                item.get(
                    "funding_adjusted_raw_expected_return_pct",
                    item["raw_expected_return_pct"],
                )
            ),
            _weight(item.get("continuous_weight_multiplier")),
        )
        for item in values
        if item.get("decision_eligible") is True
        and _safe_float(
            item.get(
                "funding_adjusted_raw_expected_return_pct",
                item.get("raw_expected_return_pct"),
            )
        )
    ]
    return {
        "score": _weighted_mean(eligible_objective),
        "raw_expected_return_pct": _weighted_mean(eligible_raw),
        "objective_expected_return_pct": _weighted_mean(eligible_objective),
        "decision_source_count": len(eligible_objective),
        "evidence": values,
    }


def _attach_funding_projection(
    evidence: dict[str, list[dict[str, Any]]],
    feature_vector: Any,
    *,
    reference_horizon_minutes: float | None = None,
    reference_horizon_source: str = "",
    require_reference_horizon: bool = False,
) -> dict[str, Any]:
    snapshot = (
        dict(feature_vector)
        if isinstance(feature_vector, dict)
        else feature_vector.to_dict()
        if hasattr(feature_vector, "to_dict")
        else dict(vars(feature_vector))
        if hasattr(feature_vector, "__dict__")
        else {}
    )
    side_contracts: dict[str, dict[str, Any]] = {}
    for side in ("long", "short"):
        horizons = [
            float(value)
            for item in evidence[side]
            if (value := _safe_float(item.get("horizon_minutes"))) is not None and value > 0
        ]
        horizon = (
            reference_horizon_minutes
            if require_reference_horizon
            else min(horizons)
            if horizons
            else None
        )
        estimate = funding_cost_estimate(snapshot, side=side, horizon_minutes=horizon)
        side_contract = estimate.to_dict()
        _safe_dict(side_contract.get("policy_provenance"))["generated_at"] = (
            str(snapshot.get("timestamp") or snapshot.get("funding_as_of") or "") or None
        )
        side_contracts[side] = side_contract
        for item in evidence[side]:
            item_horizon = _safe_float(item.get("horizon_minutes"))
            item_estimate = (
                estimate
                if item_horizon == horizon
                else funding_cost_estimate(snapshot, side=side, horizon_minutes=item_horizon)
            )
            item_projection = item_estimate.to_dict()
            _safe_dict(item_projection.get("policy_provenance"))["generated_at"] = (
                str(snapshot.get("timestamp") or snapshot.get("funding_as_of") or "") or None
            )
            item["funding_projection"] = item_projection
            item["funding_evidence_status"] = (
                "complete" if item_estimate.production_eligible else "funding_evidence_unavailable"
            )
            cashflow = item_estimate.signed_cashflow_pct
            objective = _safe_float(item.get("objective_expected_return_pct"))
            raw_return = _safe_float(item.get("raw_expected_return_pct"))
            if item_estimate.production_eligible and cashflow is not None:
                item["funding_adjusted_objective_expected_return_pct"] = (
                    objective + cashflow if objective is not None else None
                )
                item["funding_adjusted_raw_expected_return_pct"] = (
                    raw_return + cashflow if raw_return is not None else None
                )
    return {
        "long": side_contracts["long"],
        "short": side_contracts["short"],
        "evidence_complete": all(
            side_contracts[side].get("production_eligible") is True
            for side in ("long", "short")
        ),
        "selected_horizon_minutes": reference_horizon_minutes,
        "horizon_source": (
            reference_horizon_source
            if require_reference_horizon and reference_horizon_minutes is not None
            else "unavailable"
            if require_reference_horizon
            else "eligible_prediction_contract"
        ),
        "sign_convention": "positive_income_negative_cost",
    }


def _paper_quant_quality_permissions(
    strategy_mode: dict[str, Any] | None,
    ml_signal_context: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    strategy = _safe_dict(strategy_mode)
    if str(strategy.get("execution_mode") or "").lower() != "paper":
        return {}
    report = _safe_dict(strategy.get("continuous_model_weights"))
    if report.get("applied") is not True:
        return {}
    rows = _safe_dict(report.get("quant_source_weights"))
    permissions = {
        name: _safe_dict(row)
        for name, row in rows.items()
        if name in {"local_ml", "server_profit", "timeseries", "sentiment"}
        and "paper_execution_permission" in _safe_dict(row)
    }
    local = permissions.get("local_ml", {})
    if "model_quality_permissions" in local:
        version = str(_safe_dict(ml_signal_context).get("model_version") or "")
        scoped = _safe_dict(_safe_dict(local.get("model_quality_permissions")).get(version))
        if (
            scoped.get("entry_cohort_version") != ENTRY_COHORT_VERSION
            or scoped.get("prediction_score_policy_version") != PREDICTION_SCORE_POLICY_VERSION
        ):
            scoped = {}
        permissions["local_ml"] = scoped or {
            "paper_execution_permission": False,
            "paper_execution_reason": "current_model_fee_after_evidence_missing",
            "paper_execution_blockers": ["current_model_fee_after_evidence_missing"],
            "paper_execution_model_version": version or None,
            "paper_execution_evidence": {"sample_count": 0},
            "evidence_scope": "exact_decision_time_model_version",
            "entry_cohort_version": ENTRY_COHORT_VERSION,
            "prediction_score_policy_version": PREDICTION_SCORE_POLICY_VERSION,
        }
    return permissions


def _training_side_summary(
    values: list[dict[str, Any]],
    selected_horizon_minutes: float | None,
) -> dict[str, Any]:
    """Summarize directional observations without requiring promotion permission."""

    objective_values = [
        (
            float(item["objective_expected_return_pct"]),
            _weight(item.get("continuous_weight_multiplier")),
        )
        for item in values
        if item.get("training_aggregate_eligible") is True
        and _safe_float(item.get("horizon_minutes")) == selected_horizon_minutes
        and _safe_float(item.get("objective_expected_return_pct")) is not None
    ]
    raw_values = [
        (
            float(item["raw_expected_return_pct"]),
            _weight(item.get("continuous_weight_multiplier")),
        )
        for item in values
        if item.get("training_aggregate_eligible") is True
        and _safe_float(item.get("horizon_minutes")) == selected_horizon_minutes
        and _safe_float(item.get("raw_expected_return_pct")) is not None
    ]
    horizon_values = [
        float(item["horizon_minutes"])
        for item in values
        if item.get("training_aggregate_eligible") is True
        and _safe_float(item.get("horizon_minutes")) == selected_horizon_minutes
        and (_safe_float(item.get("horizon_minutes")) or 0.0) > 0
    ]
    selected = objective_values or raw_values
    return {
        "score": _weighted_mean(selected),
        "objective_expected_return_pct": _weighted_mean(objective_values),
        "raw_expected_return_pct": _weighted_mean(raw_values),
        "horizon_minutes": min(horizon_values) if horizon_values else None,
        "horizon_source_count": len(horizon_values),
        "observation_count": len(selected),
    }


def _enforce_aggregate_contract_consistency(
    evidence: dict[str, list[dict[str, Any]]],
    *,
    include_horizon: bool,
) -> list[str]:
    eligible = [
        item
        for side in ("long", "short")
        for item in evidence[side]
        if item.get("decision_eligible") is True
        or item.get("direction_comparison_eligible") is True
    ]
    fields = [
        "objective_version",
        "label_version",
        "cost_model_version",
        "profit_supervision_version",
    ]
    if include_horizon:
        fields.append("horizon_minutes")
    signatures = {tuple(item.get(field) for field in fields) for item in eligible}
    if len(signatures) <= 1:
        return []
    blockers = [
        f"direction_competition_{field}_mismatch"
        for index, field in enumerate(fields)
        if len({signature[index] for signature in signatures}) > 1
    ]
    for item in eligible:
        item["decision_eligible"] = False
        item["direction_comparison_eligible"] = False
        item["aggregate_eligible"] = False
        item["observation_only"] = True
        item["eligibility_reason"] = blockers[0]
    return blockers


def _annotate_source_direction_alignment(
    evidence: dict[str, list[dict[str, Any]]],
) -> None:
    sources = {
        str(item.get("source") or "")
        for side in ("long", "short")
        for item in evidence[side]
        if item.get("decision_eligible") is True
    }
    for source in sources:
        rows = {
            side: next(
                (
                    item
                    for item in evidence[side]
                    if item.get("decision_eligible") is True
                    and str(item.get("source") or "") == source
                ),
                None,
            )
            for side in ("long", "short")
        }
        scores = {
            side: _safe_float(_safe_dict(row).get("objective_expected_return_pct"))
            for side, row in rows.items()
        }
        preferred_side = "neutral"
        if all(score is not None for score in scores.values()):
            if scores["long"] > scores["short"]:
                preferred_side = "long"
            elif scores["short"] > scores["long"]:
                preferred_side = "short"
        for side, row in rows.items():
            if row is None:
                continue
            row["source_preferred_side"] = preferred_side
            row["direction_aligned"] = preferred_side == side


@dataclass(frozen=True, slots=True)
class EntryDirectionCompetitionPolicy:
    """Compare gross market-opportunity observations for the active scope.

    This context may guide the model toward the better side, but it cannot grant
    execution permission. The selected side still passes the execution-scoped net
    return, cost, validity, sizing, account, and exchange contracts.
    """

    def context(
        self,
        feature_vector: Any,
        ml_signal_context: dict[str, Any] | None,
        local_ai_tools_context: dict[str, Any] | None,
        market_regime: dict[str, Any] | None,
        strategy_mode: dict[str, Any] | None,
    ) -> dict[str, Any]:
        del market_regime
        execution_scope = _execution_scope(strategy_mode)
        evidence = {"long": [], "short": []}
        self._append_local_ml(evidence, ml_signal_context, execution_scope)
        self._append_server_tool(
            evidence,
            local_ai_tools_context,
            key="server_profit",
            aliases=("profit_prediction", "profit_model", "server_profit", "server_profit_model"),
            execution_scope=execution_scope,
        )
        self._append_server_tool(
            evidence,
            local_ai_tools_context,
            key="timeseries",
            aliases=(
                "time_series_prediction",
                "timeseries_prediction",
                "sequence_prediction",
                "timeseries",
                "time_series",
            ),
            execution_scope=execution_scope,
        )
        for rows in evidence.values():
            for item in rows:
                if (
                    not item.get("available")
                    or not item.get("return_distribution_contract")
                    or item.get("loss_probability") is not None
                ):
                    continue
                # Missing ordinary-loss risk blocks this side's entry, but a
                # validated return distribution still provides its baseline.
                item["direction_comparison_eligible"] = bool(
                    item.get("decision_eligible") is True
                    or item.get("direction_comparison_eligible") is True
                )
                item.update(
                    decision_eligible=False,
                    paper_eligible=False,
                    production_eligible=False,
                    observation_only=True,
                    eligibility_reason="ordinary_loss_probability_missing",
                )
        evidence_sources = sorted(
            {
                str(item.get("source") or "")
                for side in ("long", "short")
                for item in evidence[side]
                if str(item.get("source") or "")
            }
        )
        source_authorization = {
            source: {
                side: model_strategy_side_authorization(
                    ml_signal_context,
                    execution_scope=execution_scope,
                    side=side,
                    source=source,
                    allow_paper_training=execution_scope == "paper",
                )
                for side in ("long", "short")
            }
            for source in evidence_sources
        }
        direction_authorization = source_authorization.get("local_ml", {})
        for side in ("long", "short"):
            for item in evidence[side]:
                source = str(item.get("source") or "")
                authorization = _safe_dict(
                    _safe_dict(source_authorization.get(source)).get(side)
                )
                item["model_strategy_side_authorization"] = authorization
                if authorization.get("enforced") is not True:
                    continue
                if authorization.get("eligible") is True:
                    if authorization.get("paper_training_only") is True:
                        item["paper_training_only"] = True
                    continue
                # Keep otherwise-valid evidence as a counterfactual baseline.
                # It cannot authorize this side, but the selected side still
                # needs a fair long-vs-short comparison.
                item["direction_comparison_eligible"] = bool(
                    item.get("decision_eligible") is True
                    or item.get("direction_comparison_eligible") is True
                )
                item["decision_eligible"] = False
                item["paper_eligible"] = False
                item["production_eligible"] = False
                item["aggregate_eligible"] = False
                item["observation_only"] = True
                item["eligibility_reason"] = authorization.get("reason")
        if execution_scope == "paper":
            # Compare both directions before discarding a route, so the remaining
            # forecast can still provide a consistent opposite-side baseline.
            pairs = [
                tuple(item for item in evidence[side] if item["source"] in {"server_profit", "timeseries"})
                for side in ("long", "short")
            ]
            if all(same_paper_server_prediction(profit, series) for profit, series in pairs):
                for profit, series in pairs:
                    mark_duplicate_paper_server_prediction(profit, series)
        quant_weights = _paper_quant_weights(strategy_mode)
        quant_quality_permissions = _paper_quant_quality_permissions(
            strategy_mode, ml_signal_context,
        )
        if quant_weights:
            for side in ("long", "short"):
                for item in evidence[side]:
                    source = str(item.get("source") or "")
                    item["continuous_weight_multiplier"] = quant_weights.get(source, 1.0)
                    quality_permission = _safe_dict(
                        quant_quality_permissions.get(source)
                    )
                    if not quality_permission:
                        continue
                    item["paper_return_quality_governance"] = quality_permission
                    if quality_permission.get("paper_execution_permission") is True:
                        continue
                    # Historical fee-after-return quality controls promotion,
                    # not whether a complete paper prediction can be observed
                    # and settled for training.
                    item["paper_quality_observation_only"] = True
                    item["paper_quality_governance_reason"] = quality_permission.get(
                        "paper_execution_reason"
                    )
                    item["paper_quality_observation_reasons"] = list(
                        quality_permission.get("paper_execution_blockers") or []
                    ) or [
                        str(
                            quality_permission.get("paper_execution_reason")
                            or "historical_quality_permission_not_granted"
                        )
                    ]
        all_rows = [item for side in ("long", "short") for item in evidence[side]]
        authorized_horizon, authorized_horizon_source = _authorized_prediction_horizon(
            ml_signal_context,
            local_ai_tools_context,
        )
        aggregate_blockers = _enforce_aggregate_contract_consistency(
            evidence,
            include_horizon=execution_scope == "live",
        )
        horizon_selection: dict[str, Any] = {}
        selected_horizon = None
        if execution_scope == "paper" and not aggregate_blockers:
            horizon_selection = select_paper_horizon_cohort(
                (item for item in all_rows if item.get("decision_eligible") is True),
                preferred_horizon_minutes=authorized_horizon,
                source_weights=quant_weights,
                allow_horizon_fallback=True,
            )
            aggregate_blockers.extend(horizon_selection.get("blockers") or [])
            selected_horizon = _safe_float(
                horizon_selection.get("selected_horizon_minutes")
            )
            for item in all_rows:
                if item.get("decision_eligible") is not True:
                    continue
                if _safe_float(item.get("horizon_minutes")) == selected_horizon:
                    item["aggregate_eligible"] = True
                    continue
                item["decision_eligible"] = False
                item["aggregate_eligible"] = False
                item["observation_only"] = True
                item["eligibility_reason"] = "paper_prediction_horizon_not_selected"

        training_rows = [item for item in all_rows if item.get("paper_eligible") is True]
        training_horizon_selection = select_paper_horizon_cohort(
            training_rows,
            preferred_horizon_minutes=(
                selected_horizon if horizon_selection.get("fallback_used")
                else authorized_horizon if execution_scope == "paper" else None
            ),
            source_weights=quant_weights,
        )
        training_horizon = _safe_float(
            training_horizon_selection.get("selected_horizon_minutes")
        )
        funding_horizon = selected_horizon
        funding_horizon_source = "selected_prediction_cohort"
        if execution_scope == "paper" and funding_horizon is None:
            funding_horizon = authorized_horizon
            funding_horizon_source = authorized_horizon_source
        if execution_scope == "paper" and funding_horizon is None:
            funding_horizon = training_horizon
            funding_horizon_source = (
                "paper_training_horizon_cohort"
                if funding_horizon is not None
                else "unavailable"
            )
        funding_projection = _attach_funding_projection(
            evidence,
            feature_vector,
            reference_horizon_minutes=funding_horizon,
            reference_horizon_source=funding_horizon_source,
            require_reference_horizon=execution_scope == "paper",
        )

        for item in all_rows:
            item["training_aggregate_eligible"] = bool(
                item.get("paper_eligible") is True
                and _safe_float(item.get("horizon_minutes")) == training_horizon
            )
        _annotate_source_direction_alignment(evidence)
        long_side = _side_summary(evidence["long"])
        short_side = _side_summary(evidence["short"])
        long_training = _training_side_summary(evidence["long"], training_horizon)
        short_training = _training_side_summary(evidence["short"], training_horizon)
        long_score = _safe_float(long_side.get("score"))
        short_score = _safe_float(short_side.get("score"))
        source_count = int(long_side["decision_source_count"]) + int(
            short_side["decision_source_count"]
        )
        production_source_count = sum(
            1
            for side in ("long", "short")
            for item in evidence[side]
            if item.get("production_eligible") is True
            and item.get("decision_eligible") is True
        )
        available_scores = {
            side: score
            for side, score in (("long", long_score), ("short", short_score))
            if score is not None
        }
        preferred_side = "neutral"
        if available_scores:
            preferred_side = max(
                available_scores,
                key=lambda side: float(available_scores[side]),
            )
            if len(available_scores) == 2 and long_score == short_score:
                preferred_side = "neutral"
        training_scores = {
            "long": long_training.get("score"),
            "short": short_training.get("score"),
        }
        available_training_scores = {
            side: score
            for side, score in training_scores.items()
            if _safe_float(score) is not None
            and float(score) > 0.0
            and (_safe_float(
                (long_training if side == "long" else short_training).get(
                    "horizon_minutes"
                )
            ) or 0.0)
            > 0
        }
        training_preferred_side = "neutral"
        if available_training_scores:
            training_preferred_side = max(
                available_training_scores,
                key=lambda side: float(available_training_scores[side]),
            )
            if len(available_training_scores) == 2 and (
                available_training_scores["long"] == available_training_scores["short"]
            ):
                training_preferred_side = "neutral"
        result = {
            "enabled": bool(source_count),
            "execution_scope": execution_scope,
            "preferred_side": preferred_side,
            "score_gap": (
                abs(float(long_score) - float(short_score))
                if long_score is not None and short_score is not None
                else None
            ),
            "long": long_side,
            "short": short_side,
            "training_preferred_side": training_preferred_side,
            "training_long": long_training,
            "training_short": short_training,
            "training_permission": False,
            "decision_source_count": source_count,
            "paper_source_count": source_count if execution_scope == "paper" else 0,
            "production_source_count": production_source_count,
            "production_permission": False,
            "model_strategy_direction_authorization": direction_authorization,
            "model_strategy_source_authorization": source_authorization,
            "funding_projection": funding_projection,
            "policy": "execution_scoped_gross_market_observation_only_no_fixed_gap",
            "aggregate_blockers": aggregate_blockers,
            "selected_horizon_minutes": (
                horizon_selection.get("selected_horizon_minutes")
                if execution_scope == "paper"
                else None
            ),
            "horizon_cohort_selection": horizon_selection,
            "training_horizon_cohort_selection": training_horizon_selection,
            "authorized_prediction_horizon_minutes": authorized_horizon,
            "authorized_prediction_horizon_source": authorized_horizon_source,
            "policy_provenance": {
                "source": f"{execution_scope}_eligible_gross_market_models",
                "observation_window": "current_decision_model_outputs",
                "sample_count": source_count,
                "strategy_version": "2026-08-20.funding-reference-horizon.v7",
                "fallback_reason": "" if source_count else "eligible_return_models_unavailable",
            },
        }
        if quant_weights:
            result["continuous_model_weighting"] = {
                "applied": True,
                "execution_scope": "paper_only",
                "weights": quant_weights,
                "quality_permissions": quant_quality_permissions,
                "fallback": "none",
            }
        return result

    @staticmethod
    def _append_local_ml(
        evidence: dict[str, list[dict[str, Any]]],
        ml_signal_context: dict[str, Any] | None,
        execution_scope: str,
    ) -> None:
        signal = _safe_dict(ml_signal_context)
        predictions = _safe_list(signal.get("predictions"))
        influence = _safe_dict(signal.get("influence_policy"))
        production = signal_production_eligibility(signal)
        for side in ("long", "short"):
            side_policy = _safe_dict(influence.get(side))
            distribution_eligibility = signal_return_distribution_eligibility(
                signal,
                side,
            )
            contract = signal_return_distribution(signal, side)
            primary = next(
                (_safe_dict(p) for p in predictions if _safe_dict(p).get("horizon_minutes")
                 == contract.get("horizon_minutes")),
                {},
            )
            paper = signal_paper_eligibility(signal, side)
            side_multitask = _safe_dict(_safe_dict(primary.get("multitask_prediction")).get(side))
            production_eligible = bool(
                production.get("eligible") is True
                and side_policy.get("enabled") is True
                and distribution_eligibility.get("eligible") is True
            )
            paper_eligible = bool(
                paper.get("eligible") is True
                and distribution_eligibility.get("eligible") is True
            )
            fee_after = _safe_dict(primary.get("fee_after_side_selection"))
            model_score = _safe_float(_safe_dict(fee_after.get(side)).get("objective_net_return_pct"))
            score_reason = None
            comparison_eligible = False
            paper_training_only = False
            if execution_scope == "paper" and paper_eligible:
                if (
                    fee_after.get("return_semantics") != "risk_adjusted_net_after_counterfactual_execution_cost"
                    or primary.get("horizon_minutes") != contract.get("horizon_minutes")
                    or model_score is None or not isfinite(model_score)
                ):
                    score_reason = "model_fee_after_objective_missing"
                elif model_score <= 0:
                    score_reason = "model_fee_after_objective_not_positive"
                    # A non-positive risk-adjusted objective forbids an ordinary
                    # entry, but a positive fee-after mean remains a valid
                    # bounded training candidate.  Dropping the row entirely
                    # starves the paper training channel of every sample and
                    # deadlocks it at zero entries.
                    side_fee_after = _safe_dict(fee_after.get(side))
                    side_expected_net = _safe_float(
                        side_fee_after.get("expected_net_return_pct")
                    )
                    paper_training_only = bool(
                        side_expected_net is not None and side_expected_net > 0.0
                    )
                if score_reason and not paper_training_only:
                    comparison_eligible = True
                    paper_eligible = False
            eligible = (
                paper_eligible if execution_scope == "paper" else production_eligible
            )
            evidence[side].append(
                {
                    "source": "local_ml",
                    "model_version": signal.get("model_version"),
                    "side": side,
                    "available": bool(primary),
                    "decision_eligible": eligible,
                    "direction_comparison_eligible": comparison_eligible,
                    "model_fee_after_objective_pct": (
                        model_score if model_score is not None and isfinite(model_score) else None
                    ),
                    "paper_eligible": paper_eligible,
                    "paper_governance_reason": paper.get("reason"),
                    "paper_training_only": paper_training_only,
                    "paper_training_reason": (
                        "positive_fee_after_mean_with_non_positive_risk_adjusted_objective"
                        if paper_training_only
                        else None
                    ),
                    "production_eligible": production_eligible,
                    "observation_only": bool(contract and not eligible),
                    "eligibility_reason": (
                        str(paper.get("reason")) if eligible and execution_scope == "paper" and not paper_training_only
                        else "paper_training_only_positive_fee_after_mean" if paper_training_only
                        else "live_influence_and_side_readiness_confirmed" if eligible
                        else score_reason or str(
                            (
                                paper.get("reason")
                                if execution_scope == "paper"
                                else production.get("reason")
                            )
                            or "local_ml_production_governance_incomplete"
                        )
                    ),
                    "raw_expected_return_pct": contract.get(
                        "raw_expected_return_pct"
                    ),
                    "objective_expected_return_pct": contract.get(
                        "objective_expected_return_pct"
                    ),
                    "expected_net_return_pct": side_multitask.get(
                        "expected_net_return_pct"
                    ),
                    "loss_probability": signal_loss_probability(signal, side),
                    "tail_loss_probability": side_multitask.get(
                        "tail_loss_probability"
                    ),
                    "expected_execution_cost_pct": side_multitask.get(
                        "expected_execution_cost_pct"
                    ),
                    "expected_mfe_pct": side_multitask.get("expected_mfe_pct"),
                    "expected_mae_pct": side_multitask.get("expected_mae_pct"),
                    "multitask_prediction_contract": side_multitask,
                    "horizon_minutes": contract.get("horizon_minutes"),
                    "objective_version": contract.get("objective_version"),
                    "label_version": contract.get("label_version"),
                    "cost_model_version": contract.get("cost_model_version"),
                    "profit_supervision_version": contract.get(
                        "profit_supervision_version"
                    ),
                    "return_distribution_contract": contract,
                }
            )

    @staticmethod
    def _append_server_tool(
        evidence: dict[str, list[dict[str, Any]]],
        local_ai_tools_context: dict[str, Any] | None,
        *,
        key: str,
        aliases: tuple[str, ...],
        execution_scope: str,
    ) -> None:
        tools = _safe_dict(local_ai_tools_context)
        payload = first_tool_payload({"local_ai_tools": tools}, *aliases)
        production = signal_production_eligibility(payload)
        for side in ("long", "short"):
            distribution_eligibility = signal_return_distribution_eligibility(
                payload,
                side,
            )
            contract = signal_return_distribution(payload, side)
            paper = signal_paper_eligibility(payload, side)
            production_eligible = bool(
                production.get("eligible") is True
                and distribution_eligibility.get("eligible") is True
            )
            paper_eligible = bool(
                paper.get("eligible") is True
                and distribution_eligibility.get("eligible") is True
            )
            eligible = (
                paper_eligible if execution_scope == "paper" else production_eligible
            )
            evidence[side].append(
                {
                    "source": key,
                    "model_version": server_model_artifact_version(payload),
                    "side": side,
                    "available": signal_available(payload),
                    "decision_eligible": eligible,
                    "paper_eligible": paper_eligible,
                    "paper_governance_reason": paper.get("reason"),
                    "production_eligible": production_eligible,
                    "observation_only": bool(contract and not eligible),
                    "eligibility_reason": (
                        paper.get("reason")
                        if execution_scope == "paper"
                        else production.get("reason")
                    ),
                    "raw_expected_return_pct": contract.get(
                        "raw_expected_return_pct"
                    ),
                    "objective_expected_return_pct": contract.get(
                        "objective_expected_return_pct"
                    ),
                    "loss_probability": signal_loss_probability(payload, side),
                    "horizon_minutes": contract.get("horizon_minutes"),
                    "objective_version": contract.get("objective_version"),
                    "label_version": contract.get("label_version"),
                    "cost_model_version": contract.get("cost_model_version"),
                    "profit_supervision_version": contract.get(
                        "profit_supervision_version"
                    ),
                    "return_distribution_contract": contract,
                    "route_mode": payload.get("route_mode"),
                    "model": payload.get("primary_model") or payload.get("model"),
                }
            )
