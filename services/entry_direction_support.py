"""Auditable model direction and explicitly eligible expert diagnostics."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from math import isclose, isfinite
from typing import Any

from core.symbols import normalize_trading_symbol
from services.normal_paper_trade import (
    NORMAL_PAPER_TRADE_MAX_QUALITY_OBSERVATION_LOSS_PROBABILITY,
    PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
    normal_paper_current_return_ready,
    normal_paper_entry_return_ready,
)
from services.paper_training_settlements import training_feedback

INDEPENDENT_DIRECTION_SUPPORT_VERSION = "2026-12-05.scoped-paper-model-direction.v22"
PAPER_MODEL_TRADE_SCOPE = "paper_model_trade"
PAPER_TRAINING_ENTRY_SCOPE = "paper_training_entry"
MAX_PAPER_QUALITY_OBSERVATION_LOSS_PROBABILITY = (
    NORMAL_PAPER_TRADE_MAX_QUALITY_OBSERVATION_LOSS_PROBABILITY
)
RECENT_SIDE_LOSS_MIN_SAMPLES = 4
# The per-instrument guard only sees one symbol.  A side that loses across
# the whole market (long: 60 closed trades, net -11.6 USDT over five days
# while shorts earned +45.7) never reaches four samples on any single symbol,
# so training kept adding longs.  Once a side has enough trusted closed
# trades in the multiday window and their fee-after PnL is negative, pause
# new training entries on that side only.  The pause is a pure function of
# the current window: it lifts as soon as the side's window is no longer
# negative, or the losing trades age out and the sample count falls below
# the floor.
GLOBAL_SIDE_LOSS_MIN_SAMPLES = 30
# A whole-side pause must follow a meaningful loss, not a net value a fraction
# of a dollar below zero.  The first version paused on any negative net PnL, so
# a side with a 74% win rate that was net -3.47 USDT over 762 trades was
# paused.  With both sides paused nothing could open, the window could not
# change, and the pause never lifted.  The pause now also needs the window's
# profit factor (profit / loss) to be materially below one; per-instrument and
# same-cohort loss guards keep their own thresholds and still block.
GLOBAL_SIDE_LOSS_MAX_PROFIT_FACTOR = 0.9


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _fingerprint(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _quant_family(source: str) -> str:
    normalized = str(source or "").strip().lower()
    if normalized == "local_ml":
        return "local_ml"
    if normalized in {"server_profit", "timeseries", "sentiment"}:
        return "local_ai_tools"
    return normalized


def _expert_group(item: dict[str, Any]) -> str:
    source_group = str(item.get("source_group") or "").strip()
    if source_group:
        return source_group
    provider = str(item.get("provider_model") or "").strip()
    if provider:
        return f"llm:{provider}"
    return f"expert:{item.get('model_name') or 'unknown'}"


def _weight(value: Any) -> float:
    parsed = _float(value)
    return parsed if parsed is not None and parsed > 0.0 else 1.0


def _recent_side_loss_guard(
    strategy_mode: dict[str, Any] | None,
    side: str,
    symbol: str | None = None,
) -> dict[str, Any]:
    """Restrict unvalidated training for the losing instrument and side.

    Two scopes block a training entry on one side: the instrument+side
    profile (four or more trusted closed trades with negative fee-after PnL
    and a profit factor at or below one) and the whole-side multiday window
    (``GLOBAL_SIDE_LOSS_MIN_SAMPLES`` or more trusted closed trades with a
    meaningful fee-after loss, see ``GLOBAL_SIDE_LOSS_MAX_PROFIT_FACTOR``).
    A validated edge is never blocked by either.
    """

    strategy = _dict(strategy_mode)
    freshness = _dict(strategy.get("strategy_context_performance"))
    normalized_symbol = normalize_trading_symbol(symbol)
    profile = (
        _dict(
            _dict(strategy.get("symbol_side_performance")).get(
                f"{normalized_symbol}|{side}",
            )
        )
        if normalized_symbol and side in {"long", "short"}
        else {}
    )
    provenance = _dict(profile.get("policy_provenance"))
    sample_count = max(int(_float(profile.get("count")) or 0.0), 0)
    pnl = _float(profile.get("pnl"))
    profit = _float(profile.get("profit"))
    loss = _float(profile.get("loss"))
    evidence_complete = bool(
        pnl is not None
        and profit is not None
        and profit >= 0.0
        and loss is not None
        and loss >= 0.0
        and isclose(profit - loss, pnl, abs_tol=1e-5)
    )
    profit_factor = profit / loss if evidence_complete and loss > 0.0 else None
    snapshot_available = bool(
        freshness.get("available") is True
        and freshness.get("status") in {"fresh", "stale"}
        and freshness.get("source") == "background_performance_snapshot"
        and "symbol_side_perf" not in (freshness.get("failed_labels") or [])
        and profile.get("profile_scope") == "symbol_side"
        and provenance.get("source") == "trusted_closed_position_fee_after_pnl_distribution"
        and provenance.get("sample_count") == sample_count
    )
    sufficient = sample_count >= RECENT_SIDE_LOSS_MIN_SAMPLES
    negative_pnl = pnl is not None and pnl < 0.0
    risk_is_not_positive = profit_factor is not None and profit_factor <= 1.0
    blocked = bool(snapshot_available and sufficient and negative_pnl and risk_is_not_positive)
    result = {
        "enabled": snapshot_available,
        "evidence_complete": evidence_complete,
        "blocked": blocked,
        "sample_count": sample_count,
        "fee_after_pnl_usdt": pnl,
        "profit_factor": profit_factor,
        "minimum_samples": RECENT_SIDE_LOSS_MIN_SAMPLES,
        "symbol": normalized_symbol,
        "side": side,
        "profile_scope": "symbol_side",
        "lookback_days": profile.get("lookback_days"),
        "last_closed_at": profile.get("last_closed_at"),
        "reason": (
            "recent_trusted_symbol_side_loss" if blocked else "recent_side_loss_guard_not_triggered"
        ),
        "execution_scope": "paper_training_entry_only",
        "policy": "recent_trusted_symbol_side_loss_blocks_unvalidated_training_entries",
    }
    side_window = (
        _dict(_dict(strategy.get("side_performance_multiday")).get(side))
        if side in {"long", "short"}
        else {}
    )
    # The multiday window is built only from trusted closed positions and
    # carries no per-symbol provenance block, so trust it through the shared
    # snapshot freshness and its own arithmetic consistency.  Requiring a
    # provenance block here kept the live guard disabled even though the
    # window already showed 59 losing long trades.
    side_sample_count = max(int(_float(side_window.get("count")) or 0.0), 0)
    side_pnl = _float(side_window.get("pnl"))
    side_profit = _float(side_window.get("profit"))
    side_loss = _float(side_window.get("loss"))
    side_evidence_complete = bool(
        side_pnl is not None
        and side_profit is not None
        and side_profit >= 0.0
        and side_loss is not None
        and side_loss >= 0.0
        and isclose(side_profit - side_loss, side_pnl, abs_tol=1e-4)
    )
    side_snapshot_available = bool(
        freshness.get("available") is True
        and freshness.get("status") in {"fresh", "stale"}
        and freshness.get("source") == "background_performance_snapshot"
        and "multiday_side_perf" not in (freshness.get("failed_labels") or [])
        and side_window.get("profile_scope") in {None, "", "side"}
        and side_evidence_complete
    )
    # ``side_evidence_complete`` guarantees loss >= 0, so a zero-loss window
    # (no losing trades) can never be a loss pause.
    side_profit_factor = (
        side_profit / side_loss if side_evidence_complete and side_loss > 0.0 else None
    )
    side_significant_loss = bool(
        side_pnl is not None
        and side_pnl < 0.0
        and side_profit_factor is not None
        and side_profit_factor <= GLOBAL_SIDE_LOSS_MAX_PROFIT_FACTOR
    )
    side_blocked = bool(
        side_snapshot_available
        and side_sample_count >= GLOBAL_SIDE_LOSS_MIN_SAMPLES
        and side_significant_loss
    )
    if side_blocked and not blocked:
        result.update(
            blocked=True,
            reason="recent_trusted_side_loss",
            policy="recent_trusted_side_loss_pauses_unvalidated_training_entries",
        )
    result.update(
        {
            "side_sample_count": side_sample_count,
            "side_fee_after_pnl_usdt": side_pnl,
            "side_minimum_samples": GLOBAL_SIDE_LOSS_MIN_SAMPLES,
            "side_blocked": side_blocked,
            "side_enabled": side_snapshot_available,
            "side_profit_factor": side_profit_factor,
            "side_maximum_profit_factor": GLOBAL_SIDE_LOSS_MAX_PROFIT_FACTOR,
            "side_evidence_complete": side_evidence_complete,
            "side_lookback_days": side_window.get("lookback_days"),
        }
    )
    return result


def _weighted_mean(
    rows: list[dict[str, Any]],
    key: str,
    *,
    require_complete: bool = False,
) -> float | None:
    values = [
        (_float(item.get(key)), _weight(item.get("continuous_weight_multiplier"))) for item in rows
    ]
    eligible = [(value, weight) for value, weight in values if value is not None]
    if require_complete and len(eligible) != len(values):
        return None
    total_weight = sum(weight for _, weight in eligible)
    if total_weight <= 0.0:
        return None
    return sum(float(value) * weight for value, weight in eligible) / total_weight


def _quant_family_summaries(
    evidence_rows: list[dict[str, Any]],
    execution_cost_pct: float,
    *,
    include_direction_comparison_observations: bool = False,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for item in evidence_rows:
        if not isinstance(item, dict):
            continue
        if item.get("decision_eligible") is not True and not (
            include_direction_comparison_observations
            and item.get("direction_comparison_eligible") is True
        ):
            continue
        family = _quant_family(str(item.get("source") or ""))
        if not family:
            continue
        raw_expected = _float(item.get("raw_expected_return_pct"))
        objective_expected = _float(item.get("objective_expected_return_pct"))
        horizon = _float(item.get("horizon_minutes"))
        if raw_expected is None or objective_expected is None or not horizon or horizon <= 0:
            continue
        grouped.setdefault((family, horizon), []).append(item)

    summaries: list[dict[str, Any]] = []
    for (family, horizon), rows in sorted(grouped.items()):
        raw_expected = _weighted_mean(rows, "raw_expected_return_pct")
        objective_expected = _weighted_mean(rows, "objective_expected_return_pct")
        loss_probability = _weighted_mean(
            [
                {
                    **item,
                    "resolved_loss_probability": (
                        item.get("loss_probability")
                        if _float(item.get("loss_probability")) is not None
                        else None
                    ),
                }
                for item in rows
            ],
            "resolved_loss_probability",
            require_complete=True,
        )
        if raw_expected is None or objective_expected is None:
            continue
        summaries.append(
            {
                "family": family,
                "sources": sorted({str(item.get("source") or "").strip() for item in rows}),
                "raw_expected_return_pct": raw_expected,
                "objective_expected_return_pct": objective_expected,
                "expected_net_return_pct": raw_expected - execution_cost_pct,
                "objective_net_return_pct": objective_expected - execution_cost_pct,
                "loss_probability": loss_probability,
                "horizon_minutes": horizon,
                "paper_training_only": any(
                    item.get("paper_training_only") is True for item in rows
                ),
            }
        )
    return summaries


def summarize_paper_quantitative_evidence(
    direction_competition: dict[str, Any] | None,
    selected_side: str,
    *,
    execution_cost_pct: float | None,
    support_scope: str = PAPER_MODEL_TRADE_SCOPE,
) -> dict[str, Any]:
    """Build the cost-complete model summary that experts may inspect pre-decision."""

    side = str(selected_side or "").lower()
    competition = _dict(direction_competition)
    evidence_rows = _dict(competition.get(side)).get("evidence")
    if not isinstance(evidence_rows, list):
        evidence_rows = []
    parsed_cost = _float(execution_cost_pct)
    execution_cost_complete = bool(parsed_cost is not None and parsed_cost > 0.0)
    applied_cost = float(parsed_cost or 0.0)
    if support_scope == PAPER_MODEL_TRADE_SCOPE:
        opposite_side = "short" if side == "long" else "long"
        opposite_rows = _dict(competition.get(opposite_side)).get("evidence")
        opposite_rows = opposite_rows if isinstance(opposite_rows, list) else []
        qualified_rows = [
            row
            for row in evidence_rows
            if isinstance(row, dict)
            and row.get("decision_eligible") is True
            and row.get("paper_training_only") is not True
            and _dict(row.get("paper_return_quality_governance")).get("paper_execution_permission")
            is True
            and normal_paper_entry_return_ready(
                (_float(row.get("raw_expected_return_pct")) or 0.0) - applied_cost,
                (_float(row.get("objective_expected_return_pct")) or 0.0) - applied_cost,
            )
            and any(
                _dict(opposite).get("source") == row.get("source")
                and _float(_dict(opposite).get("horizon_minutes"))
                == _float(row.get("horizon_minutes"))
                and (_float(_dict(opposite).get("raw_expected_return_pct")) is not None)
                and (_float(_dict(opposite).get("objective_expected_return_pct")) is not None)
                and float(row["raw_expected_return_pct"])
                > float(opposite["raw_expected_return_pct"])
                and float(row["objective_expected_return_pct"])
                > float(opposite["objective_expected_return_pct"])
                for opposite in opposite_rows
            )
        ]
        # Prefer a current, directional ordinary edge. Historical permission
        # alone must not hide a positive training side behind a losing tool.
        if qualified_rows:
            evidence_rows = qualified_rows

    family_summaries = _quant_family_summaries(evidence_rows, applied_cost)
    by_horizon: dict[float, list[dict[str, Any]]] = {}
    for item in family_summaries:
        horizon = _float(item.get("horizon_minutes"))
        if horizon is not None and horizon > 0.0:
            by_horizon.setdefault(horizon, []).append(item)
    horizon_candidates = [
        {
            "horizon_minutes": horizon,
            "family_summaries": rows,
            "expected_net_return_pct": sum(float(item["expected_net_return_pct"]) for item in rows)
            / len(rows),
            "objective_net_return_pct": sum(
                float(item["objective_net_return_pct"]) for item in rows
            )
            / len(rows),
            "loss_probability": _weighted_mean(
                [
                    {
                        "loss_probability": item.get("loss_probability"),
                        "continuous_weight_multiplier": 1.0,
                    }
                    for item in rows
                ],
                "loss_probability",
                require_complete=True,
            ),
        }
        for horizon, rows in sorted(by_horizon.items())
        if rows
    ]
    cohort_selection = _dict(competition.get("horizon_cohort_selection"))
    cohort_horizon = _float(
        cohort_selection.get("selected_horizon_minutes")
        or competition.get("selected_horizon_minutes")
    )
    selected_horizon = next(
        (
            item
            for item in horizon_candidates
            if _float(item.get("horizon_minutes")) == cohort_horizon
        ),
        None,
    )
    if selected_horizon is None and cohort_horizon is None:
        selected_horizon = (
            max(
                horizon_candidates,
                key=lambda item: (
                    float(item["expected_net_return_pct"]),
                    float(item["objective_net_return_pct"]),
                    len(item["family_summaries"]),
                    -float(item["loss_probability"] or 1.0),
                    -float(item["horizon_minutes"]),
                ),
            )
            if horizon_candidates
            else None
        )
    family_summaries = list(_dict(selected_horizon).get("family_summaries") or [])
    positive_families = [
        item
        for item in family_summaries
        if (
            (_float(item.get("raw_expected_return_pct")) or 0.0) > 0.0
            if support_scope == PAPER_TRAINING_ENTRY_SCOPE
            else (_float(item.get("expected_net_return_pct")) or 0.0) > 0.0
        )
    ]
    loss_probabilities = [
        float(value)
        for item in family_summaries
        if (value := _float(item.get("loss_probability"))) is not None
    ]
    expected_net_return_pct = (
        sum(float(item["expected_net_return_pct"]) for item in family_summaries)
        / len(family_summaries)
        if family_summaries
        else None
    )
    objective_net_return_pct = (
        sum(float(item["objective_expected_return_pct"]) for item in family_summaries)
        / len(family_summaries)
        - applied_cost
        if family_summaries
        else None
    )
    raw_expected_return_pct = (
        sum(float(item["raw_expected_return_pct"]) for item in family_summaries)
        / len(family_summaries)
        if family_summaries
        else None
    )
    return {
        "version": INDEPENDENT_DIRECTION_SUPPORT_VERSION,
        "scope": support_scope,
        "selected_side": side if side in {"long", "short"} else "neutral",
        "execution_cost_pct": parsed_cost,
        "execution_cost_complete": execution_cost_complete,
        "expected_net_return_pct": expected_net_return_pct,
        "raw_expected_return_pct": raw_expected_return_pct,
        "objective_net_return_pct": objective_net_return_pct,
        "loss_probability": (
            sum(loss_probabilities) / len(loss_probabilities)
            if loss_probabilities and len(loss_probabilities) == len(family_summaries)
            else None
        ),
        "prediction_horizon_minutes": _dict(selected_horizon).get("horizon_minutes"),
        "available_prediction_horizons": [
            item.get("horizon_minutes")
            for item in cohort_selection.get("available_horizon_groups") or []
            if _float(_dict(item).get("horizon_minutes")) is not None
        ]
        or sorted(by_horizon),
        "horizon_selection_policy": (
            cohort_selection.get("selection_reason") or "best_fee_after_return_coherent_horizon"
        ),
        "positive_quant_sources": sorted(
            {source for item in positive_families for source in item.get("sources") or []}
        ),
        "quant_evidence_families": sorted(str(item["family"]) for item in positive_families),
        "quant_family_summaries": family_summaries,
        "diagnostic_only": True,
        "production_permission": False,
    }


def _fingerprint_payload(value: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.get(key)
        for key in (
            "version",
            "support_scope",
            "eligible",
            "selected_side",
            "execution_cost_pct",
            "execution_cost_complete",
            "expected_net_return_pct",
            "objective_net_return_pct",
            "loss_probability",
            "prediction_horizon_minutes",
            "available_prediction_horizons",
            "horizon_selection_policy",
            "positive_quant_sources",
            "quant_evidence_families",
            "quant_family_count",
            "single_quant_family",
            "conflicting_quant_families",
            "quant_family_summaries",
            "aligned_expert_count",
            "opposition_expert_count",
            "hold_expert_count",
            "auditable_expert_count",
            "aligned_expert_groups",
            "opposition_expert_groups",
            "independent_support_groups",
            "independent_support_group_count",
            "strong_expert_opposition",
            "blocking_reasons",
            "production_permission",
            "quant_quality_permissions",
            "current_edge_validated",
            "paper_quality_observation_only",
            "paper_quality_observation_reasons",
            "paper_training_only",
            "paper_training_reasons",
            "recent_side_loss_guard",
        )
    }


def assess_directional_entry_support(
    direction_competition: dict[str, Any] | None,
    expert_opinions: list[dict[str, Any]] | None,
    selected_side: str,
    *,
    support_scope: str = "governed_return_candidate",
    execution_cost_pct: float | None = None,
    strategy_mode: dict[str, Any] | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    """Use quantitative return evidence for eligibility and experts for diagnostics.

    Expert opinions can contribute conflict diagnostics only when their producer
    explicitly opts them into direction support. They never authorize an entry.
    """

    side = str(selected_side or "").lower()
    opposite_side = "short" if side == "long" else "long"
    paper_scope = support_scope in {
        PAPER_MODEL_TRADE_SCOPE,
        PAPER_TRAINING_ENTRY_SCOPE,
    }
    training_scope = support_scope == PAPER_TRAINING_ENTRY_SCOPE
    recent_side_loss_guard = _recent_side_loss_guard(strategy_mode, side, symbol)
    competition = _dict(direction_competition)
    quantitative = summarize_paper_quantitative_evidence(
        direction_competition,
        side,
        execution_cost_pct=execution_cost_pct,
        support_scope=support_scope,
    )
    parsed_cost = _float(quantitative.get("execution_cost_pct"))
    execution_cost_complete = quantitative.get("execution_cost_complete") is True
    family_summaries = list(quantitative.get("quant_family_summaries") or [])
    prediction_horizon_minutes = _float(quantitative.get("prediction_horizon_minutes"))
    selected_evidence = _dict(competition.get(side)).get("evidence")
    selected_evidence = selected_evidence if isinstance(selected_evidence, list) else []
    cohort_sources = {
        str(source)
        for item in family_summaries
        for source in item.get("sources") or []
        if str(source).strip()
    }
    quant_quality_permissions: dict[str, dict[str, Any]] = {}
    for value in selected_evidence:
        row = _dict(value)
        source = str(row.get("source") or "")
        governance = _dict(row.get("paper_return_quality_governance"))
        if source in cohort_sources and governance:
            quant_quality_permissions[source] = {
                key: governance.get(key)
                for key in (
                    "paper_execution_permission",
                    "paper_execution_reason",
                    "paper_execution_blockers",
                    "paper_execution_evidence_source",
                    "paper_execution_evidence",
                    "break_even_contract",
                )
            }
    if paper_scope:
        opposite_rows = _dict(competition.get(opposite_side)).get("evidence")
        opposite_summaries = _quant_family_summaries(
            [row for row in opposite_rows if str(_dict(row).get("source") or "") in cohort_sources]
            if isinstance(opposite_rows, list)
            else [],
            float(_float(quantitative.get("execution_cost_pct")) or 0.0),
            include_direction_comparison_observations=True,
        )
        opposite_by_family = {
            str(item.get("family") or ""): item
            for item in opposite_summaries
            if _float(item.get("horizon_minutes")) == prediction_horizon_minutes
        }
        directional_families = []
        conflicting_families = []
        for item in family_summaries:
            family = str(item.get("family") or "")
            opposite = opposite_by_family.get(family)
            selected_raw = _float(item.get("raw_expected_return_pct"))
            selected_objective = _float(item.get("objective_expected_return_pct"))
            opposite_raw = _float(_dict(opposite).get("raw_expected_return_pct"))
            opposite_objective = _float(_dict(opposite).get("objective_expected_return_pct"))
            aligned = bool(
                opposite is not None
                and selected_raw is not None
                and selected_objective is not None
                and opposite_raw is not None
                and opposite_objective is not None
                and selected_raw > opposite_raw
                and selected_objective > opposite_objective
            )
            item["direction_aligned"] = aligned
            item["opposite_raw_expected_return_pct"] = opposite_raw
            item["opposite_objective_expected_return_pct"] = opposite_objective
            positive_expected_net = bool((_float(item.get("expected_net_return_pct")) or 0.0) > 0.0)
            current_contract_ready = bool(
                positive_expected_net
                if not training_scope
                else (
                    selected_raw is not None
                    and opposite_raw is not None
                    and selected_raw > opposite_raw
                )
            )
            if aligned and current_contract_ready:
                directional_families.append(item)
            elif current_contract_ready:
                conflicting_families.append(item)
    else:
        directional_families = [
            item
            for item in family_summaries
            if (_float(item.get("raw_expected_return_pct")) or 0.0) > 0.0
            and (_float(item.get("objective_expected_return_pct")) or 0.0) > 0.0
        ]
        conflicting_families = []
    # The aggregate summary contains every model family at the selected
    # horizon, including families that are counter-directional or whose
    # current fee-after return is non-positive.  Those rows remain valuable
    # diagnostics, but they must not be averaged back into the selected
    # direction after the directional contract has already excluded them.
    # Otherwise one valid positive family is silently vetoed by an unrelated
    # negative family and the entry funnel collapses to ``no_direction``.
    effective_families = list(directional_families)
    if paper_scope and not training_scope:
        entry_families = [
            item
            for item in effective_families
            if normal_paper_entry_return_ready(
                item.get("expected_net_return_pct"),
                item.get("objective_net_return_pct"),
            )
        ]
        if entry_families:
            # Apply the existing entry return gate before combining families.
            # Nonpositive objectives remain visible as observations but cannot
            # cancel an independently cost-complete positive entry family.
            effective_families = entry_families
            conflicting_families = [
                item
                for item in conflicting_families
                if normal_paper_entry_return_ready(
                    item.get("expected_net_return_pct"),
                    item.get("objective_net_return_pct"),
                )
            ]
    effective_expected_net_return_pct = _weighted_mean(
        effective_families,
        "expected_net_return_pct",
    )
    effective_raw_expected_return_pct = _weighted_mean(
        effective_families,
        "raw_expected_return_pct",
    )
    effective_objective_net_return_pct = _weighted_mean(
        effective_families,
        "objective_net_return_pct",
    )
    effective_loss_probability = _weighted_mean(
        effective_families,
        "loss_probability",
        require_complete=True,
    )
    quantitative_sources = sorted(
        {source for item in effective_families for source in item.get("sources") or []}
    )
    strategy = _dict(strategy_mode)
    if paper_scope and quantitative_sources:
        cohort_rows = [
            row
            for row in selected_evidence
            if isinstance(row, dict)
            and row.get("source") in quantitative_sources
            and row.get("decision_eligible") is True
            and _float(row.get("horizon_minutes")) == prediction_horizon_minutes
        ]
        if "paper_training_settlements" in strategy or any(
            row.get("model_version") for row in cohort_rows
        ):
            versions_by_family: dict[str, set[str | None]] = {}
            for source in quantitative_sources:
                family = _quant_family(source)
                versions_by_family.setdefault(family, set()).update(
                    str(row["model_version"]) if row.get("model_version") else None
                    for row in cohort_rows
                    if row["source"] == source
                )
            model_versions = {
                family: next(iter(versions)) if len(versions) == 1 else None
                for family, versions in versions_by_family.items()
            }
            # The loss feedback gates training entries only, and every new
            # training entry is sized under the training budget.  Both paper
            # scopes (the live selection path and the training scope) must
            # therefore compare settlements taken under that same budget:
            # losses of the former larger budget are a different cohort, and
            # losses of this budget must still be able to stop the channel.
            feedback_by_family = {
                family: training_feedback(
                    strategy.get("paper_training_settlements"),
                    version=version,
                    side=side,
                    horizon=prediction_horizon_minutes,
                    family=family,
                    risk_fraction_cap=(
                        PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION if paper_scope else None
                    ),
                )
                for family, version in model_versions.items()
            }
            recent_side_loss_guard["training_risk_fraction_cap"] = (
                PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION if paper_scope else None
            )
            recent_side_loss_guard["training_model_versions"] = model_versions
            if len(feedback_by_family) == 1:
                recent_side_loss_guard["training_cohort"] = next(iter(feedback_by_family.values()))
            else:
                recent_side_loss_guard["training_cohorts"] = feedback_by_family
            if blocked := next(
                (row for row in feedback_by_family.values() if row["blocked"]), None
            ):
                recent_side_loss_guard.update(blocked=True, reason=blocked["reason"])
    quant_quality_permissions = {
        source: permission
        for source, permission in quant_quality_permissions.items()
        if source in quantitative_sources
    }
    quality_observation_reasons = sorted(
        {
            str(reason)
            for permission in quant_quality_permissions.values()
            if permission.get("paper_execution_permission") is not True
            for reason in (
                permission.get("paper_execution_blockers")
                or [permission.get("paper_execution_reason")]
            )
            if str(reason).strip()
        }
    )
    quality_permission_missing = any(
        _dict(quant_quality_permissions.get(source)).get("paper_execution_permission") is not True
        for source in quantitative_sources
    )
    quant_families = sorted(str(item["family"]) for item in effective_families)
    direction_training_only = any(
        item.get("paper_training_only") is True for item in effective_families
    )
    # When no family survives directional screening, retain the complete
    # aggregate values for diagnostics and blocking reasons.  They are never
    # used to authorize an entry because ``quant_families`` remains empty.
    expected_net_return_pct = _float(
        effective_expected_net_return_pct
        if effective_families
        else quantitative.get("expected_net_return_pct")
    )
    raw_expected_return_pct = _float(
        effective_raw_expected_return_pct
        if effective_families
        else quantitative.get("raw_expected_return_pct")
    )
    objective_net_return_pct = _float(
        effective_objective_net_return_pct
        if effective_families
        else quantitative.get("objective_net_return_pct")
    )
    loss_probability = _float(
        effective_loss_probability if effective_families else quantitative.get("loss_probability")
    )
    auditable_experts = [
        item
        for item in expert_opinions or []
        if isinstance(item, dict)
        and item.get("entry_support_eligible") is True
        and (_float(item.get("effective_weight")) or 0.0) > 0.0
        and item.get("trace_only_fallback") is not True
        and str(item.get("reasoning") or "").strip()
        and str(item.get("action") or "").lower() in {"long", "short", "hold"}
    ]
    aligned = [item for item in auditable_experts if str(item.get("action") or "").lower() == side]
    opposition = [
        item for item in auditable_experts if str(item.get("action") or "").lower() == opposite_side
    ]
    holds = [item for item in auditable_experts if str(item.get("action") or "").lower() == "hold"]
    aligned_groups = sorted({_expert_group(item) for item in aligned})
    opposition_groups = sorted({_expert_group(item) for item in opposition})
    support_groups = sorted(
        {f"quant:{family}" for family in quant_families}
        | {f"expert:{group}" for group in aligned_groups}
    )
    strong_expert_opposition = bool(len(opposition_groups) >= 2 and len(opposition) > len(aligned))
    # Historical quality governs promotion. Current negative loss quantiles
    # increase the sizing stress budget; they do not negate a positive mean.
    current_edge_validated = bool(
        execution_cost_complete
        and normal_paper_current_return_ready(expected_net_return_pct, objective_net_return_pct)
        and quant_families
        and not strong_expert_opposition
    )
    quality_observation_only = bool(
        quality_permission_missing and not current_edge_validated and not training_scope
    )
    blockers: list[str] = []
    if paper_scope and not family_summaries:
        # Report why the model was excluded before aggregation. Its rejected
        # score must never become an input to the entry decision.
        for row in selected_evidence:
            reason = _dict(row).get("eligibility_reason")
            if _dict(row).get("source") == "local_ml" and reason in (
                "model_fee_after_objective_not_positive",
                "model_fee_after_objective_missing",
            ):
                blockers.append(reason)
    if side not in {"long", "short"}:
        blockers.append("direction_support_side_missing")
    if paper_scope and not execution_cost_complete:
        blockers.append("direction_support_execution_cost_incomplete")
    if (
        paper_scope
        and not training_scope
        and (expected_net_return_pct is None or expected_net_return_pct <= 0.0)
    ):
        blockers.append("direction_support_expected_net_not_positive")
    if paper_scope and not training_scope and objective_net_return_pct is None:
        blockers.append("direction_support_objective_net_missing")
    if (
        paper_scope
        and not training_scope
        and (
            loss_probability is None
            or loss_probability > MAX_PAPER_QUALITY_OBSERVATION_LOSS_PROBABILITY
        )
    ):
        blockers.append(
            "direction_support_loss_probability_missing"
            if loss_probability is None
            else "direction_support_quality_observation_loss_probability_too_high"
        )
    if not quant_families:
        if not family_summaries:
            blockers.append("direction_support_quant_evidence_missing")
        elif expected_net_return_pct is None or expected_net_return_pct <= 0.0:
            blockers.append("direction_support_expected_net_not_positive")
        else:
            blockers.append("direction_support_quant_family_conflict")
    if paper_scope and conflicting_families:
        blockers.append("direction_support_quant_family_conflict")
    if prediction_horizon_minutes is None or prediction_horizon_minutes <= 0.0:
        blockers.append("direction_support_prediction_horizon_missing")
    if paper_scope:
        if strong_expert_opposition:
            blockers.append("direction_support_strong_expert_opposition")

    result = {
        "version": INDEPENDENT_DIRECTION_SUPPORT_VERSION,
        "support_scope": support_scope,
        "eligible": not blockers,
        "reason": ("independent_positive_direction_support_ready" if not blockers else blockers[0]),
        "selected_side": side if side in {"long", "short"} else "neutral",
        "execution_cost_pct": parsed_cost,
        "execution_cost_complete": execution_cost_complete,
        "expected_net_return_pct": expected_net_return_pct,
        "raw_expected_return_pct": raw_expected_return_pct,
        "objective_net_return_pct": objective_net_return_pct,
        "loss_probability": loss_probability,
        "prediction_horizon_minutes": prediction_horizon_minutes,
        "available_prediction_horizons": list(
            quantitative.get("available_prediction_horizons") or []
        ),
        "horizon_selection_policy": quantitative.get("horizon_selection_policy"),
        "positive_quant_sources": quantitative_sources,
        "quantitative_sources": quantitative_sources,
        "quant_evidence_families": quant_families,
        "quant_family_count": len(quant_families),
        "single_quant_family": len(quant_families) == 1,
        "conflicting_quant_families": sorted(
            str(item.get("family") or "")
            for item in conflicting_families
            if str(item.get("family") or "")
        ),
        "quant_family_summaries": family_summaries,
        "quant_quality_permissions": quant_quality_permissions,
        "current_edge_validated": current_edge_validated,
        "paper_quality_observation_only": quality_observation_only,
        "paper_quality_observation_reasons": quality_observation_reasons,
        "paper_training_only": training_scope or direction_training_only,
        "paper_training_reasons": (
            [
                *(
                    ["model_direction_authorized_for_paper_training_only"]
                    if direction_training_only
                    else ["historical_quality_gate_is_observation_only"]
                ),
                "current_directional_evidence_is_training_eligible",
            ]
            if training_scope or direction_training_only
            else []
        ),
        "aligned_expert_count": len(aligned),
        "opposition_expert_count": len(opposition),
        "hold_expert_count": len(holds),
        "auditable_expert_count": len(auditable_experts),
        "aligned_expert_groups": aligned_groups,
        "opposition_expert_groups": opposition_groups,
        "independent_support_groups": support_groups,
        "independent_support_group_count": len(support_groups),
        "strong_expert_opposition": strong_expert_opposition,
        "recent_side_loss_guard": recent_side_loss_guard,
        "blocking_reasons": list(dict.fromkeys(blockers)),
        "production_permission": False,
        "policy_provenance": {
            "source": "family_balanced_model_return_distributions_and_live_execution_cost",
            "observation_window": "current_pre_order_direction_support",
            "sample_count": len(family_summaries),
            "generated_at": datetime.now(UTC).isoformat(),
            "strategy_version": INDEPENDENT_DIRECTION_SUPPORT_VERSION,
            "fallback_reason": "",
        },
    }
    result["contract_fingerprint"] = _fingerprint(_fingerprint_payload(result))
    return result


def assess_paper_model_trade_support(
    direction_competition: dict[str, Any] | None,
    expert_opinions: list[dict[str, Any]] | None,
    selected_side: str,
    *,
    execution_cost_pct: float | None,
    strategy_mode: dict[str, Any] | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    return assess_directional_entry_support(
        direction_competition,
        expert_opinions,
        selected_side,
        support_scope=PAPER_MODEL_TRADE_SCOPE,
        execution_cost_pct=execution_cost_pct,
        strategy_mode=strategy_mode,
        symbol=symbol,
    )


def directional_entry_support_reasons(value: Any, selected_side: str) -> list[str]:
    support = _dict(value)
    reasons: list[str] = []
    if support.get("version") != INDEPENDENT_DIRECTION_SUPPORT_VERSION:
        reasons.append("direction_support_version_invalid")
    if support.get("eligible") is not True:
        reasons.append("direction_support_not_eligible")
    if support.get("selected_side") != str(selected_side or "").lower():
        reasons.append("direction_support_side_mismatch")
    if support.get("support_scope") in {
        PAPER_MODEL_TRADE_SCOPE,
        PAPER_TRAINING_ENTRY_SCOPE,
    }:
        if support.get("execution_cost_complete") is not True:
            reasons.append("direction_support_execution_cost_incomplete")
        if support.get("support_scope") == PAPER_MODEL_TRADE_SCOPE:
            expected_net = _float(support.get("expected_net_return_pct"))
            if expected_net is None or expected_net <= 0.0:
                reasons.append("direction_support_expected_net_not_positive")
            objective_net = _float(support.get("objective_net_return_pct"))
            if objective_net is None:
                reasons.append("direction_support_objective_net_missing")
        elif support.get("paper_training_only") is not True:
            reasons.append("paper_training_scope_marker_missing")
    if not support.get("quant_evidence_families"):
        if not support.get("quant_family_summaries"):
            reasons.append("direction_support_quant_evidence_missing")
        elif (_float(support.get("expected_net_return_pct")) or 0.0) <= 0.0:
            reasons.append("direction_support_expected_net_not_positive")
        else:
            reasons.append("direction_support_quant_family_conflict")
    horizon = _float(support.get("prediction_horizon_minutes"))
    if horizon is None or horizon <= 0.0:
        reasons.append("direction_support_prediction_horizon_missing")
    if support.get("support_scope") in {
        PAPER_MODEL_TRADE_SCOPE,
        PAPER_TRAINING_ENTRY_SCOPE,
    }:
        if support.get("conflicting_quant_families"):
            reasons.append("direction_support_quant_family_conflict")
        if support.get("strong_expert_opposition") is True:
            reasons.append("direction_support_strong_expert_opposition")
        observation_reasons = [
            str(reason)
            for reason in support.get("paper_quality_observation_reasons") or []
            if str(reason).strip()
        ]
        observation_only = support.get("paper_quality_observation_only") is True
        if observation_only and not observation_reasons:
            reasons.append("direction_support_quality_observation_reason_missing")
        loss_probability = _float(support.get("loss_probability"))
        if (
            support.get("support_scope") == PAPER_TRAINING_ENTRY_SCOPE
            and support.get("paper_training_only") is not True
        ):
            reasons.append("paper_training_scope_marker_missing")
        if (
            observation_only
            or support.get("support_scope") in {PAPER_MODEL_TRADE_SCOPE, PAPER_TRAINING_ENTRY_SCOPE}
        ) and (
            loss_probability is None
            or loss_probability > MAX_PAPER_QUALITY_OBSERVATION_LOSS_PROBABILITY
        ):
            reasons.append(
                "direction_support_loss_probability_missing"
                if loss_probability is None
                else "direction_support_quality_observation_loss_probability_too_high"
            )
    if support.get("blocking_reasons"):
        reasons.append("direction_support_contains_blockers")
    if support.get("contract_fingerprint") != _fingerprint(_fingerprint_payload(support)):
        reasons.append("direction_support_fingerprint_mismatch")
    return list(dict.fromkeys(reasons))
