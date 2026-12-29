from __future__ import annotations

import pytest

from services.entry_direction_support import (
    PAPER_MODEL_TRADE_SCOPE,
    PAPER_TRAINING_ENTRY_SCOPE,
    assess_directional_entry_support,
    assess_paper_model_trade_support,
    directional_entry_support_reasons,
    summarize_paper_quantitative_evidence,
)
from services.normal_paper_trade import (
    PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
    build_normal_paper_trade_contract,
    normal_paper_entry_contract_reasons,
    select_normal_paper_trade_side,
)


def _row(source: str, *, raw: float = 0.4, objective: float = 0.2) -> dict:
    return {
        "source": source,
        "decision_eligible": True,
        "raw_expected_return_pct": raw,
        "objective_expected_return_pct": objective,
        "horizon_minutes": 30,
        "loss_probability": 0.3,
        "return_distribution_contract": {"tail_loss_probability": 0.3},
    }


def _opinion(name: str, action: str, *, source_group: str) -> dict:
    return {
        "model_name": name,
        "action": action,
        "reasoning": "auditable",
        "effective_weight": 0.2,
        "source_group": source_group,
        "trace_only_fallback": False,
        "entry_support_eligible": True,
    }


def _loss_strategy(side: str, symbol: str = "BTC/USDT") -> dict:
    return {
        "strategy_context_performance": {
            "available": True,
            "status": "fresh",
            "age_seconds": 1.0,
            "source": "background_performance_snapshot",
            "failed_labels": [],
        },
        "symbol_side_performance": {
            f"{symbol}|{side}": {
                "count": 4,
                "profit": 1.0,
                "loss": 3.0,
                "pnl": -2.0,
                "profile_scope": "symbol_side",
                "policy_provenance": {
                    "source": "trusted_closed_position_fee_after_pnl_distribution",
                    "sample_count": 4,
                },
            },
        },
    }


def _training_support(
    side: str,
    strategy: dict,
    *,
    verified: bool = False,
    raw: float = 0.6,
    symbol: str = "BTC/USDT",
) -> dict:
    from tests.normal_paper_test_fixtures import paper_quality_permissions

    opposite = "short" if side == "long" else "long"
    row = _row("local_ml", raw=raw, objective=0.4)
    row["paper_return_quality_governance"] = (
        paper_quality_permissions()["local_ml"]
        if verified
        else {"paper_execution_permission": False}
    )
    return assess_paper_model_trade_support(
        {
            side: {"evidence": [row]},
            opposite: {"evidence": [_row("local_ml", raw=-0.6, objective=-0.8)]},
        },
        [],
        side,
        execution_cost_pct=0.1,
        strategy_mode=strategy,
        symbol=symbol,
    )


@pytest.mark.parametrize("side", ["long", "short"])
def test_recent_trusted_side_loss_blocks_training_without_forcing_opposite(side: str) -> None:
    strategy = _loss_strategy(side)
    support = _training_support(side, strategy)
    assert support["recent_side_loss_guard"]["blocked"] is True
    selection = select_normal_paper_trade_side({side: support})
    assert selection["selected_side"] == "neutral"
    assert "direction_support_recent_side_loss" in selection["blocking_reasons"]
    rejected = selection["by_side"][side]
    assert rejected["eligible"] is False
    assert rejected["reason"] == "direction_support_recent_side_loss"
    assert rejected["blocking_reasons"] == [rejected["reason"]]
    assert support["eligible"] is True  # The upstream assessment remains unchanged.
    opposite = "short" if side == "long" else "long"
    other = _training_support(opposite, strategy, raw=0.05)
    assert select_normal_paper_trade_side({side: support, opposite: other})["selected"] is False
    other = _training_support(opposite, strategy)
    assert (
        select_normal_paper_trade_side({side: support, opposite: other})["selected_side"]
        == opposite
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "unavailable",
        "expired",
        "partial_failure",
        "wrong_source",
        "few_samples",
        "incomplete",
        "inconsistent",
        "recovered",
        "untrusted_profile",
        "all_sides_profile",
        "other_symbol",
        "missing_symbol",
        "global_loss_only",
        "sample_count_mismatch",
    ],
)
def test_side_loss_guard_ignores_unusable_or_recovered_settlement_evidence(mutation: str) -> None:
    strategy = _loss_strategy("short")
    snapshot = strategy["strategy_context_performance"]
    bucket = strategy["symbol_side_performance"]["BTC/USDT|short"]
    symbol = "BTC/USDT"
    if mutation == "unavailable":
        snapshot["available"] = False
    elif mutation == "expired":
        snapshot["status"] = "expired_background_refresh"
    elif mutation == "partial_failure":
        snapshot["failed_labels"] = ["symbol_side_perf"]
    elif mutation == "wrong_source":
        snapshot["source"] = "untrusted"
    elif mutation == "few_samples":
        bucket["count"] = 3
    elif mutation == "incomplete":
        bucket.pop("profit")
    elif mutation == "inconsistent":
        bucket["pnl"] = -20.0
    elif mutation == "recovered":
        bucket.update({"profit": 4.0, "loss": 3.0, "pnl": 1.0})
    elif mutation == "untrusted_profile":
        bucket["policy_provenance"]["source"] = "untrusted"
    elif mutation == "all_sides_profile":
        bucket["profile_scope"] = "symbol"
    elif mutation == "other_symbol":
        symbol = "ETH/USDT"
    elif mutation == "missing_symbol":
        symbol = ""
    elif mutation == "global_loss_only":
        strategy["side_performance_multiday"] = {"short": bucket}
        strategy["symbol_side_performance"] = {}
    elif mutation == "sample_count_mismatch":
        bucket["policy_provenance"]["sample_count"] = 50
    support = _training_support("short", strategy, symbol=symbol)
    assert support["recent_side_loss_guard"]["blocked"] is False
    assert select_normal_paper_trade_side({"short": support})["selected"] is True


@pytest.mark.parametrize("symbol", ["BTC/USDT", "BTC/USDT:USDT", "BTC-USDT-SWAP"])
def test_symbol_side_loss_guard_matches_canonical_instrument(symbol: str) -> None:
    support = _training_support("short", _loss_strategy("short"), symbol=symbol)
    assert support["recent_side_loss_guard"]["symbol"] == "BTC/USDT"
    assert support["recent_side_loss_guard"]["blocked"] is True


def _side_window(
    count: int, pnl: float, *, profit: float | None = None, loss: float | None = None
) -> dict:
    profit = profit if profit is not None else max(pnl, 0.0) + 1.0
    loss = loss if loss is not None else max(-pnl, 0.0) + 1.0
    # Mirrors DailySidePerformanceService.build_window: trusted closed trades
    # only, and no per-symbol provenance block.
    return {
        "count": count,
        "wins": count if pnl >= 0 else 0,
        "losses": 0 if pnl >= 0 else count,
        "profit": profit,
        "loss": loss,
        "pnl": pnl,
        "avg_pnl": round(pnl / count, 6) if count else 0.0,
        "lookback_days": 5.0,
    }


@pytest.mark.parametrize("side", ["long", "short"])
def test_trusted_whole_side_loss_pauses_training_on_every_instrument(side: str) -> None:
    # A side losing across the whole market never reaches four samples on any
    # single symbol, so the instrument guard alone kept admitting longs.
    strategy = _loss_strategy(side)
    strategy["symbol_side_performance"] = {}
    strategy["side_performance_multiday"] = {side: _side_window(60, -11.6)}
    for symbol in ("BTC/USDT", "ETH/USDT", "SOL/USDT"):
        support = _training_support(side, strategy, symbol=symbol)
        guard = support["recent_side_loss_guard"]
        assert guard["blocked"] is True
        assert guard["reason"] == "recent_trusted_side_loss"
        assert guard["policy"] == "recent_trusted_side_loss_pauses_unvalidated_training_entries"
        assert guard["side_blocked"] is True
        assert guard["side_sample_count"] == 60
        assert guard["side_fee_after_pnl_usdt"] == pytest.approx(-11.6)
        assert guard["execution_scope"] == "paper_training_entry_only"
        selection = select_normal_paper_trade_side({side: support})
        assert selection["selected_side"] == "neutral"
        assert "direction_support_recent_side_loss" in selection["blocking_reasons"]
    opposite = "short" if side == "long" else "long"
    other = _training_support(opposite, strategy)
    assert _training_support(opposite, strategy)["recent_side_loss_guard"]["blocked"] is False
    assert select_normal_paper_trade_side({opposite: other})["selected_side"] == opposite


def test_whole_side_loss_pause_lifts_when_the_side_window_recovers() -> None:
    strategy = _loss_strategy("long")
    strategy["symbol_side_performance"] = {}
    strategy["side_performance_multiday"] = {"long": _side_window(60, 0.5)}
    support = _training_support("long", strategy)
    guard = support["recent_side_loss_guard"]
    assert guard["blocked"] is False
    assert guard["side_blocked"] is False
    assert guard["reason"] == "recent_side_loss_guard_not_triggered"
    assert select_normal_paper_trade_side({"long": support})["selected_side"] == "long"


def test_whole_side_loss_pause_lifts_when_losing_trades_age_out() -> None:
    strategy = _loss_strategy("long")
    strategy["symbol_side_performance"] = {}
    strategy["side_performance_multiday"] = {"long": _side_window(29, -11.6)}
    support = _training_support("long", strategy)
    assert support["recent_side_loss_guard"]["blocked"] is False
    assert support["recent_side_loss_guard"]["side_blocked"] is False
    assert select_normal_paper_trade_side({"long": support})["selected_side"] == "long"


def test_whole_side_pause_ignores_a_barely_negative_window() -> None:
    # Live shape: 762 closed shorts, 74% win rate, net -3.47 USDT.  The first
    # version of the pause blocked on any negative net, which paused both
    # sides at once; nothing could then open and the window could not recover.
    strategy = _loss_strategy("short")
    strategy["symbol_side_performance"] = {}
    window = _side_window(762, -3.47, profit=565.0, loss=568.47)
    strategy["side_performance_multiday"] = {"short": window}
    support = _training_support("short", strategy)
    guard = support["recent_side_loss_guard"]
    assert guard["side_enabled"] is True
    assert guard["side_sample_count"] == 762
    assert guard["side_profit_factor"] == pytest.approx(565.0 / 568.47)
    assert guard["side_blocked"] is False
    assert select_normal_paper_trade_side({"short": support})["selected_side"] == "short"


@pytest.mark.parametrize(
    "profit,loss",
    [
        (90.0, 100.0),  # exactly at the maximum profit factor: still a loss pause
        (5.0, 100.0),  # heavy loss
        (0.0, 100.0),  # no winning trades at all
    ],
)
def test_whole_side_pause_still_blocks_a_meaningful_loss(profit: float, loss: float) -> None:
    strategy = _loss_strategy("short")
    strategy["symbol_side_performance"] = {}
    pnl = profit - loss
    strategy["side_performance_multiday"] = {
        "short": _side_window(60, pnl, profit=profit, loss=loss)
    }
    support = _training_support("short", strategy)
    guard = support["recent_side_loss_guard"]
    assert guard["side_blocked"] is True
    assert guard["reason"] == "recent_trusted_side_loss"
    assert select_normal_paper_trade_side({"short": support})["selected_side"] == "neutral"


def test_whole_side_pause_keeps_per_instrument_and_cohort_loss_guards() -> None:
    # Relaxing the whole-side threshold must not open a symbol that is itself
    # losing.
    strategy = _loss_strategy("short")
    strategy["side_performance_multiday"] = {
        "short": _side_window(762, -3.47, profit=565.0, loss=568.47)
    }
    support = _training_support("short", strategy)
    guard = support["recent_side_loss_guard"]
    assert guard["side_blocked"] is False
    assert guard["blocked"] is True
    assert guard["reason"] == "recent_trusted_symbol_side_loss"
    assert select_normal_paper_trade_side({"short": support})["selected_side"] == "neutral"


@pytest.mark.parametrize(
    "mutation",
    [
        "unavailable",
        "expired",
        "partial_failure",
        "wrong_source",
        "inconsistent_window",
        "negative_component",
    ],
)
def test_whole_side_loss_guard_ignores_unusable_window_evidence(mutation: str) -> None:
    strategy = _loss_strategy("long")
    strategy["symbol_side_performance"] = {}
    window = _side_window(60, -11.6)
    strategy["side_performance_multiday"] = {"long": window}
    snapshot = strategy["strategy_context_performance"]
    if mutation == "unavailable":
        snapshot["available"] = False
    elif mutation == "expired":
        snapshot["status"] = "expired_background_refresh"
    elif mutation == "partial_failure":
        snapshot["failed_labels"] = ["multiday_side_perf"]
    elif mutation == "wrong_source":
        snapshot["source"] = "untrusted"
    elif mutation == "inconsistent_window":
        window["pnl"] = -50.0
    elif mutation == "negative_component":
        window["loss"] = -12.6
    support = _training_support("long", strategy)
    assert support["recent_side_loss_guard"]["blocked"] is False
    assert support["recent_side_loss_guard"]["side_blocked"] is False
    assert select_normal_paper_trade_side({"long": support})["selected_side"] == "long"


def test_whole_side_loss_pause_cannot_veto_validated_current_entry_or_contracts() -> None:
    strategy = _loss_strategy("long")
    strategy["symbol_side_performance"] = {}
    strategy["side_performance_multiday"] = {"long": _side_window(60, -11.6)}
    verified = _training_support("long", strategy, verified=True)
    assert verified["recent_side_loss_guard"]["blocked"] is True
    selection = select_normal_paper_trade_side({"long": verified})
    assert selection["selection_reason"] == "strategy_edge_selected"
    assert (
        normal_paper_entry_contract_reasons(
            build_normal_paper_trade_contract(
                symbol="BTC/USDT",
                side="long",
                selection_reason=selection["selection_reason"],
                direction_support=selection["selected_support"],
            )
        )
        == []
    )

    training = _training_support("long", strategy)
    training["paper_training_only"] = True
    assert (
        build_normal_paper_trade_contract(
            symbol="BTC/USDT",
            side="long",
            selection_reason="paper_training_entry",
            direction_support=training,
        )
        == {}
    )


def test_instrument_loss_does_not_pause_the_whole_side_on_other_instruments() -> None:
    strategy = _loss_strategy("short")
    support = _training_support("short", strategy, symbol="ETH/USDT")
    guard = support["recent_side_loss_guard"]
    assert guard["blocked"] is False
    assert guard["side_blocked"] is False
    assert guard["side_sample_count"] == 0
    assert select_normal_paper_trade_side({"short": support})["selected_side"] == "short"


def test_recent_side_loss_cannot_veto_independently_validated_current_entry() -> None:
    support = _training_support("short", _loss_strategy("short"), verified=True)
    selection = select_normal_paper_trade_side({"short": support})
    assert selection["selection_reason"] == "strategy_edge_selected"
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="short",
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )
    assert normal_paper_entry_contract_reasons(contract) == []


def test_direct_training_contract_cannot_bypass_recent_side_loss_guard() -> None:
    support = _training_support("short", _loss_strategy("short"))
    support["paper_training_only"] = True
    assert (
        build_normal_paper_trade_contract(
            symbol="BTC/USDT",
            side="short",
            selection_reason="paper_training_entry",
            direction_support=support,
        )
        == {}
    )


@pytest.mark.parametrize("validated", [False, True])
@pytest.mark.parametrize(
    ("source", "cohort", "family"),
    [
        ("local_ml", "a|long|30", "local_ml"),
        ("server_profit", "local_ai_tools|a|long|30", "local_ai_tools"),
    ],
)
def test_versioned_cross_symbol_feedback_only_restricts_training(validated, source, cohort, family):
    from tests.normal_paper_test_fixtures import paper_quality_permissions

    entry = {
        **_row(source),
        "model_version": "a",
        "paper_return_quality_governance": paper_quality_permissions()["local_ml"],
        "paper_training_only": not validated,
    }
    # Training entries are sized under the training budget, so their guard
    # compares the settlements of that budget only.
    training_cohort = f"{cohort}|cap{PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION:g}"
    strategy = {
        "paper_training_settlements": {
            "status": "complete",
            "profiles": {
                training_cohort: {
                    "sample_count": 5,
                    "symbol_count": 4,
                    "losing_symbols": 3,
                    "net_usdt": -4,
                },
            },
        }
    }
    support = assess_paper_model_trade_support(
        {
            "long": {"evidence": [entry]},
            "short": {"evidence": [_row(source, raw=-1, objective=-1)]},
        },
        [],
        "long",
        execution_cost_pct=0.1,
        strategy_mode=strategy,
        symbol="NEW/USDT",
    )
    feedback = support["recent_side_loss_guard"]["training_cohort"]
    assert feedback["blocked"]
    assert feedback["cohort"] == training_cohort
    assert support["recent_side_loss_guard"]["training_risk_fraction_cap"] == (
        PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION
    )
    assert support["recent_side_loss_guard"]["training_model_versions"] == {family: "a"}
    selection = select_normal_paper_trade_side({"long": support})
    assert selection["selected"] is validated
    if not validated:
        assert (
            build_normal_paper_trade_contract(
                symbol="NEW/USDT",
                side="long",
                selection_reason="paper_training_entry",
                direction_support=support,
            )
            == {}
        )


def test_training_loss_feedback_is_scoped_to_the_training_risk_budget():
    from tests.normal_paper_test_fixtures import paper_quality_permissions

    old_cap = 0.005
    training_cap = PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION
    entry = {
        **_row("local_ml"),
        "model_version": "a",
        "paper_return_quality_governance": paper_quality_permissions()["local_ml"],
        "paper_training_only": True,
    }
    losing = {"sample_count": 5, "symbol_count": 4, "losing_symbols": 3, "net_usdt": -4}

    def guard_for(profiles, scope):
        strategy = {"paper_training_settlements": {"status": "complete", "profiles": profiles}}
        support = assess_directional_entry_support(
            {
                "long": {"evidence": [entry]},
                "short": {"evidence": [_row("local_ml", raw=-1, objective=-1)]},
            },
            [],
            "long",
            support_scope=scope,
            execution_cost_pct=0.1,
            strategy_mode=strategy,
            symbol="NEW/USDT",
        )
        return support["recent_side_loss_guard"]

    # The live selection path (ordinary scope) and the training scope both gate
    # training entries, which are sized under the training budget.
    for scope in (PAPER_MODEL_TRADE_SCOPE, PAPER_TRAINING_ENTRY_SCOPE):
        old_only = guard_for({f"a|long|30|cap{old_cap:g}": losing}, scope)
        assert old_only["blocked"] is False, scope
        assert old_only["training_cohort"]["reason"] == "no_cross_symbol_training_loss"
        assert old_only["training_risk_fraction_cap"] == training_cap
        assert old_only["training_cohort"]["cohort"] == f"a|long|30|cap{training_cap:g}"
        # Losses settled under the training budget itself still block it.
        same_budget = guard_for({f"a|long|30|cap{training_cap:g}": losing}, scope)
        assert same_budget["blocked"] is True, scope
        assert same_budget["training_cohort"]["reason"] == "cross_symbol_training_loss"
        # Settlements without a persisted cap are not attributed to any budget.
        assert guard_for({"a|long|30|cap_unknown": losing}, scope)["blocked"] is False


@pytest.mark.parametrize("qualified_source", ["local_ml", "server_profit"])
def test_qualified_model_keeps_normal_entry_with_unqualified_observation_tools(
    qualified_source: str,
) -> None:
    qualified = _row(qualified_source, raw=0.6, objective=0.4)
    qualified["paper_return_quality_governance"] = {
        "paper_execution_permission": True,
        "paper_execution_evidence": {
            "sample_count": 30,
            "average_return": 0.3,
            "return_lcb": 0.2,
            "profit_factor": 2.0,
            "profit_factor_above_break_even": True,
        },
        "break_even_contract": {
            "average_return_above_zero": True,
            "return_lcb_above_zero": True,
            "profit_factor_above_one": True,
        },
    }
    observation = _row("timeseries", raw=0.5, objective=-0.8)
    observation["paper_return_quality_governance"] = {
        "paper_execution_permission": False,
        "paper_execution_blockers": ["fee_after_return_quality_evidence_missing"],
    }
    competition = {
        "long": {"evidence": [qualified, observation]},
        "short": {
            "evidence": [
                _row(qualified_source, raw=-0.6, objective=-0.8),
                _row("timeseries", raw=10.0, objective=8.0),
            ]
        },
    }

    support = assess_paper_model_trade_support(
        competition,
        [],
        "long",
        execution_cost_pct=0.1,
    )
    selection = select_normal_paper_trade_side({"long": support})

    assert support["quantitative_sources"] == [qualified_source]
    assert set(support["quant_quality_permissions"]) == {qualified_source}
    assert support["expected_net_return_pct"] == pytest.approx(0.5)
    assert support["objective_net_return_pct"] == pytest.approx(0.3)
    assert selection["selection_reason"] == "strategy_edge_selected"
    assert selection["selected_support"].get("paper_training_only") is not True
    assert competition["long"]["evidence"] == [qualified, observation]

    training = summarize_paper_quantitative_evidence(
        competition,
        "long",
        execution_cost_pct=0.1,
        support_scope=PAPER_TRAINING_ENTRY_SCOPE,
    )
    assert training["positive_quant_sources"] == sorted(
        [qualified_source, "timeseries"],
    )


def test_negative_objective_with_unproven_history_cannot_create_training_entry() -> None:
    row = _row("local_ml", raw=0.6, objective=-0.2)
    row["paper_return_quality_governance"] = {"paper_execution_permission": True}
    support = assess_paper_model_trade_support(
        {
            "long": {"evidence": [row]},
            "short": {"evidence": [_row("local_ml", raw=-0.6, objective=-0.8)]},
        },
        [],
        "long",
        execution_cost_pct=0.1,
    )

    selection = select_normal_paper_trade_side({"long": support})

    assert selection["selected"] is False
    assert selection["selected_side"] == "neutral"
    assert "direction_support_risk_adjusted_return_not_positive" in selection["blocking_reasons"]
    assert selection["production_permission"] is False


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize(
    "raw,loss_probability,selected",
    [
        (0.6, 0.3, True),
        (0.05, 0.3, False),
        (0.6, 0.7, False),
    ],
)
def test_training_direction_never_inherits_ordinary_quality_permission(
    side,
    raw,
    loss_probability,
    selected,
) -> None:
    opposite = "short" if side == "long" else "long"
    row = _row("local_ml", raw=raw, objective=raw - 0.1)
    row["paper_training_only"] = True
    row["loss_probability"] = loss_probability
    row["paper_return_quality_governance"] = {
        "paper_execution_permission": True,
        "paper_execution_evidence": {
            "sample_count": 30,
            "average_return": 0.3,
            "return_lcb": 0.2,
            "profit_factor": 2.0,
            "profit_factor_above_break_even": True,
        },
        "break_even_contract": {
            "average_return_above_zero": True,
            "return_lcb_above_zero": True,
            "profit_factor_above_one": True,
        },
    }
    support = assess_paper_model_trade_support(
        {
            side: {"evidence": [row]},
            opposite: {"evidence": [_row("local_ml", raw=-raw, objective=-raw - 0.1)]},
        },
        [],
        side,
        execution_cost_pct=0.1,
    )
    selection = select_normal_paper_trade_side({side: support})
    assert selection["selected"] is selected
    if selected:
        from services.normal_paper_trade import build_normal_paper_trade_contract

        assert support["paper_training_only"] is True
        assert selection["selection_reason"] == "paper_training_entry"
        contract = build_normal_paper_trade_contract(
            symbol="BTC/USDT",
            side=side,
            selection_reason=selection["selection_reason"],
            direction_support=selection["selected_support"],
        )
        assert contract["authorized"] is False
        assert "normal_paper_trade_training_shadow_only" in normal_paper_entry_contract_reasons(contract)
        assert contract["paper_training_only"] is True
        assert contract["production_permission"] is False
        assert (
            build_normal_paper_trade_contract(
                symbol="BTC/USDT",
                side=side,
                selection_reason="strategy_edge_selected",
                direction_support=selection["selected_support"],
            )
            == {}
        )


@pytest.mark.parametrize("side", ["long", "short"])
def test_negative_qualified_tool_cannot_hide_positive_training_direction(side) -> None:
    opposite = "short" if side == "long" else "long"
    training = _row("local_ml", raw=0.6, objective=0.2)
    training["paper_training_only"] = True
    training["paper_return_quality_governance"] = {"paper_execution_permission": True}
    tool = _row("server_profit", raw=-0.6, objective=-0.8)
    tool["paper_return_quality_governance"] = {"paper_execution_permission": True}
    support = assess_paper_model_trade_support(
        {
            side: {"evidence": [training, tool]},
            opposite: {
                "evidence": [
                    _row("local_ml", raw=-0.6, objective=-0.8),
                    _row("server_profit", raw=0.6, objective=-0.2),
                ]
            },
        },
        [],
        side,
        execution_cost_pct=0.1,
    )
    selection = select_normal_paper_trade_side({side: support})
    assert support["eligible"] is True
    assert support["quant_evidence_families"] == ["local_ml"]
    assert selection["selected_side"] == side
    assert selection["selection_reason"] == "paper_training_entry"


def test_governed_candidate_still_requires_positive_objective_evidence() -> None:
    support = assess_directional_entry_support(
        {"long": {"evidence": [_row("local_ml")]}},
        [
            _opinion("trend", "long", source_group="llm:trend"),
            _opinion("momentum", "long", source_group="llm:momentum"),
            _opinion("risk", "hold", source_group="llm:risk"),
        ],
        "long",
    )

    assert support["eligible"] is True
    assert support["quant_evidence_families"] == ["local_ml"]
    assert directional_entry_support_reasons(support, "long") == []


def test_single_complete_quant_family_can_authorize_paper_direction() -> None:
    support = assess_paper_model_trade_support(
        {
            "long": {
                "evidence": [
                    _row("server_profit"),
                    _row("timeseries"),
                    _row("sentiment"),
                ]
            },
            "short": {
                "evidence": [
                    _row("server_profit", raw=-0.2, objective=-0.3),
                    _row("timeseries", raw=-0.1, objective=-0.2),
                    _row("sentiment", raw=-0.1, objective=-0.2),
                ]
            },
        },
        [],
        "long",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is True
    assert support["quant_evidence_families"] == ["local_ai_tools"]
    assert support["quant_family_count"] == 1
    assert support["single_quant_family"] is True
    assert support["quantitative_sources"] == [
        "sentiment",
        "server_profit",
        "timeseries",
    ]
    assert support["blocking_reasons"] == []


def test_all_hold_experts_do_not_block_auditable_paper_model_direction() -> None:
    support = assess_paper_model_trade_support(
        {
            "long": {"evidence": [_row("local_ml"), _row("server_profit")]},
            "short": {
                "evidence": [
                    _row("local_ml", raw=-0.2, objective=-0.3),
                    _row("server_profit", raw=-0.1, objective=-0.2),
                ]
            },
        },
        [
            _opinion("trend", "hold", source_group="llm:trend"),
            _opinion("momentum", "hold", source_group="llm:momentum"),
            _opinion("risk", "hold", source_group="llm:risk"),
        ],
        "long",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is True
    assert support["hold_expert_count"] == 3
    assert support["aligned_expert_count"] == 0
    assert support["blocking_reasons"] == []


def test_negative_net_paper_direction_is_analysis_only() -> None:
    support = assess_paper_model_trade_support(
        {"long": {"evidence": [_row("local_ml", raw=0.05, objective=-0.2)]}},
        [],
        "long",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is False
    assert support["expected_net_return_pct"] == pytest.approx(-0.05)
    assert support["objective_net_return_pct"] == pytest.approx(-0.3)
    assert support["quant_evidence_families"] == []
    assert "direction_support_expected_net_not_positive" in support["blocking_reasons"]


def test_two_independent_expert_groups_can_block_strong_opposition() -> None:
    support = assess_paper_model_trade_support(
        {
            "long": {"evidence": [_row("local_ml"), _row("server_profit")]},
            "short": {
                "evidence": [
                    _row("local_ml", raw=-0.2, objective=-0.3),
                    _row("server_profit", raw=-0.1, objective=-0.2),
                ]
            },
        },
        [
            _opinion("trend", "long", source_group="llm:trend"),
            _opinion("sentiment", "short", source_group="llm:sentiment"),
            _opinion("position", "short", source_group="llm:position"),
        ],
        "long",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is False
    assert support["strong_expert_opposition"] is True
    assert "direction_support_strong_expert_opposition" in support["blocking_reasons"]


def test_observation_only_experts_do_not_count_as_directional_opposition() -> None:
    opinions = [
        {
            **_opinion("trend", "long", source_group="llm:trend"),
            "entry_support_eligible": False,
        },
        {
            **_opinion("sentiment", "long", source_group="llm:sentiment"),
            "entry_support_eligible": False,
        },
        _opinion("momentum", "hold", source_group="llm:momentum"),
    ]
    support = assess_paper_model_trade_support(
        {
            "short": {"evidence": [_row("local_ml")]},
            "long": {
                "evidence": [
                    _row("local_ml", raw=-0.2, objective=-0.3),
                ]
            },
        },
        opinions,
        "short",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is True
    assert support["auditable_expert_count"] == 1
    assert support["aligned_expert_count"] == 0
    assert support["opposition_expert_count"] == 0
    assert support["strong_expert_opposition"] is False


def test_explicitly_eligible_experts_still_count_as_directional_opposition() -> None:
    opinions = [
        {
            **_opinion("trend", "long", source_group="llm:trend"),
            "entry_support_eligible": True,
        },
        {
            **_opinion("sentiment", "long", source_group="llm:sentiment"),
            "entry_support_eligible": True,
        },
        {
            **_opinion("momentum", "short", source_group="llm:momentum"),
            "entry_support_eligible": True,
        },
    ]
    support = assess_paper_model_trade_support(
        {
            "short": {"evidence": [_row("local_ml")]},
            "long": {
                "evidence": [
                    _row("local_ml", raw=-0.2, objective=-0.3),
                ]
            },
        },
        opinions,
        "short",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is False
    assert support["strong_expert_opposition"] is True
    assert "direction_support_strong_expert_opposition" in support["blocking_reasons"]


def test_observation_only_expert_opposition_does_not_block_governed_candidate() -> None:
    support = assess_directional_entry_support(
        {
            "long": {"evidence": [_row("local_ml"), _row("server_profit")]},
            "short": {
                "evidence": [
                    _row("local_ml", raw=-0.2, objective=-0.3),
                    _row("server_profit", raw=-0.1, objective=-0.2),
                ]
            },
        },
        [
            {
                **_opinion("trend", "short", source_group="llm:trend"),
                "entry_support_eligible": False,
            },
            {
                **_opinion("sentiment", "short", source_group="llm:sentiment"),
                "entry_support_eligible": False,
            },
            {
                **_opinion("momentum", "hold", source_group="llm:momentum"),
                "entry_support_eligible": False,
            },
        ],
        "long",
        support_scope="governed_return_candidate",
    )

    assert support["eligible"] is True
    assert support["auditable_expert_count"] == 0
    assert support["strong_expert_opposition"] is False
    assert directional_entry_support_reasons(support, "long") == []


@pytest.mark.parametrize(
    ("competition", "cost", "expected_reason"),
    [
        ({"long": {"evidence": []}}, 0.1, "direction_support_quant_evidence_missing"),
        (
            {"long": {"evidence": [_row("local_ml")]}},
            None,
            "direction_support_execution_cost_incomplete",
        ),
        (
            {
                "long": {
                    "evidence": [
                        {
                            **_row("local_ml"),
                            "horizon_minutes": None,
                        }
                    ]
                }
            },
            0.1,
            "direction_support_quant_evidence_missing",
        ),
    ],
)
def test_paper_support_rejects_incomplete_market_or_cost_facts(
    competition: dict,
    cost: float | None,
    expected_reason: str,
) -> None:
    support = assess_paper_model_trade_support(
        competition,
        [],
        "long",
        execution_cost_pct=cost,
    )

    assert support["eligible"] is False
    assert expected_reason in support["blocking_reasons"]


def test_support_fingerprint_detects_tampering() -> None:
    support = assess_paper_model_trade_support(
        {"short": {"evidence": [_row("local_ml")]}},
        [],
        "short",
        execution_cost_pct=0.1,
    )
    support["aligned_expert_count"] = 99

    assert "direction_support_fingerprint_mismatch" in (
        directional_entry_support_reasons(support, "short")
    )


def test_paper_quantitative_summary_is_available_before_expert_support() -> None:
    local_ml = _row("local_ml", raw=0.05, objective=-0.2)
    server_profit = _row("server_profit", raw=0.35, objective=-0.1)
    timeseries = _row("timeseries", raw=0.25, objective=0.05)
    for row, probability in ((local_ml, 0.5), (server_profit, 0.3), (timeseries, 0.2)):
        row["return_distribution_contract"] = {"tail_loss_probability": probability}

    summary = summarize_paper_quantitative_evidence(
        {"long": {"evidence": [local_ml, server_profit, timeseries]}},
        "long",
        execution_cost_pct=0.1,
    )

    assert summary["diagnostic_only"] is True
    assert summary["production_permission"] is False
    assert summary["execution_cost_complete"] is True
    assert summary["expected_net_return_pct"] == pytest.approx(0.075)
    assert summary["quant_evidence_families"] == ["local_ai_tools"]


def test_paper_quantitative_summary_never_averages_different_horizons() -> None:
    server_profit = _row("server_profit", raw=0.2, objective=0.1)
    server_profit["horizon_minutes"] = 10
    timeseries = _row("timeseries", raw=0.8, objective=0.4)
    timeseries["horizon_minutes"] = 60

    summary = summarize_paper_quantitative_evidence(
        {"long": {"evidence": [server_profit, timeseries]}},
        "long",
        execution_cost_pct=0.1,
    )

    assert summary["available_prediction_horizons"] == [10.0, 60.0]
    assert summary["prediction_horizon_minutes"] == 60.0
    assert summary["expected_net_return_pct"] == pytest.approx(0.7)
    assert summary["objective_net_return_pct"] == pytest.approx(0.3)
    assert summary["quant_family_summaries"][0]["sources"] == ["timeseries"]
    assert summary["horizon_selection_policy"] == ("best_fee_after_return_coherent_horizon")

    support = assess_paper_model_trade_support(
        {"long": {"evidence": [server_profit, timeseries]}},
        [],
        "long",
        execution_cost_pct=0.1,
    )
    assert support["prediction_horizon_minutes"] == 60.0
    assert support["available_prediction_horizons"] == [10.0, 60.0]
    assert support["eligible"] is False
    assert "direction_support_quant_family_conflict" in (
        directional_entry_support_reasons(support, "long")
    )


def test_paper_quantitative_summary_inherits_direction_cohort_selection() -> None:
    server_profit = _row("server_profit", raw=0.2, objective=0.1)
    server_profit["horizon_minutes"] = 10
    timeseries = _row("timeseries", raw=0.8, objective=0.4)
    timeseries["horizon_minutes"] = 60
    competition = {
        "selected_horizon_minutes": 10.0,
        "horizon_cohort_selection": {
            "selected_horizon_minutes": 10.0,
            "selection_reason": "highest_continuous_weight_then_shortest_horizon",
            "available_horizon_groups": [
                {"horizon_minutes": 10.0},
                {"horizon_minutes": 60.0},
            ],
        },
        "long": {"evidence": [server_profit, timeseries]},
    }

    summary = summarize_paper_quantitative_evidence(
        competition,
        "long",
        execution_cost_pct=0.1,
    )

    assert summary["prediction_horizon_minutes"] == 10.0
    assert summary["available_prediction_horizons"] == [10.0, 60.0]
    assert summary["expected_net_return_pct"] == pytest.approx(0.1)
    assert summary["quant_family_summaries"][0]["sources"] == ["server_profit"]
    assert summary["horizon_selection_policy"] == (
        "highest_continuous_weight_then_shortest_horizon"
    )


def test_two_independent_quant_families_must_prefer_the_same_side() -> None:
    competition = {
        "selected_horizon_minutes": 30.0,
        "horizon_cohort_selection": {"selected_horizon_minutes": 30.0},
        "long": {"evidence": [_row("local_ml"), _row("timeseries")]},
        "short": {
            "evidence": [
                _row("local_ml", raw=-0.2, objective=-0.3),
                _row("timeseries", raw=-0.1, objective=-0.2),
            ]
        },
    }

    support = assess_paper_model_trade_support(
        competition,
        [],
        "long",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is True
    assert support["quant_evidence_families"] == ["local_ai_tools", "local_ml"]

    competition["short"]["evidence"][1] = _row("timeseries", raw=0.8, objective=0.6)
    conflicted = assess_paper_model_trade_support(
        competition,
        [],
        "long",
        execution_cost_pct=0.1,
    )

    assert conflicted["eligible"] is False
    assert conflicted["quant_evidence_families"] == ["local_ml"]
    assert conflicted["conflicting_quant_families"] == ["local_ai_tools"]
    assert "direction_support_quant_family_conflict" in conflicted["blocking_reasons"]


def test_paper_positive_mean_uses_negative_downside_as_risk_evidence() -> None:
    competition = {
        "selected_horizon_minutes": 5.0,
        "horizon_cohort_selection": {"selected_horizon_minutes": 5.0},
        "short": {
            "evidence": [
                {
                    **_row("local_ml", raw=0.37, objective=-0.61),
                    "horizon_minutes": 5.0,
                }
            ]
        },
        "long": {
            "evidence": [
                {
                    **_row("local_ml", raw=-0.37, objective=-2.25),
                    "horizon_minutes": 5.0,
                }
            ]
        },
    }

    support = assess_paper_model_trade_support(
        competition,
        [
            _opinion("trend", "hold", source_group="llm:shared"),
            _opinion("risk", "hold", source_group="llm:shared"),
        ],
        "short",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is True
    assert support["expected_net_return_pct"] == pytest.approx(0.27)
    assert support["objective_net_return_pct"] == pytest.approx(-0.71)
    assert support["quant_evidence_families"] == ["local_ml"]
    assert support["current_edge_validated"] is True
    assert directional_entry_support_reasons(support, "short") == []


def test_negative_non_directional_family_does_not_veto_positive_direction() -> None:
    support = assess_paper_model_trade_support(
        {
            "short": {
                "evidence": [
                    _row("local_ml", raw=0.25, objective=0.20),
                    _row("timeseries", raw=-0.05, objective=-0.10),
                ]
            },
            "long": {
                "evidence": [
                    _row("local_ml", raw=-0.25, objective=-0.30),
                    _row("timeseries", raw=0.05, objective=0.10),
                ]
            },
        },
        [],
        "short",
        execution_cost_pct=0.10,
    )

    assert support["eligible"] is True
    assert support["quant_evidence_families"] == ["local_ml"]
    assert support["expected_net_return_pct"] == pytest.approx(0.15)
    assert support["objective_net_return_pct"] == pytest.approx(0.10)
    assert support["raw_expected_return_pct"] == pytest.approx(0.25)
    assert support["blocking_reasons"] == []


@pytest.mark.parametrize("side", ["long", "short"])
def test_negative_objective_family_cannot_veto_cost_complete_training_entry(side) -> None:
    opposite = "short" if side == "long" else "long"
    positive = _row("local_ml", raw=1.4951299186, objective=0.4161063399)
    negative = _row("timeseries", raw=1.112952, objective=-0.427602)
    for row in (positive, negative):
        row["paper_return_quality_governance"] = {
            "paper_execution_permission": False,
            "paper_execution_reason": "current_model_fee_after_evidence_missing",
            "paper_execution_blockers": ["current_model_fee_after_evidence_missing"],
        }
    competition = {
        side: {"evidence": [positive, negative]},
        opposite: {
            "evidence": [
                _row("local_ml", raw=-1.4951299186, objective=-3.45),
                _row("timeseries", raw=-1.112952, objective=-3.07),
            ]
        },
    }

    support = assess_paper_model_trade_support(
        competition,
        [],
        side,
        execution_cost_pct=0.126794,
    )
    selection = select_normal_paper_trade_side({side: support})

    assert support["quantitative_sources"] == ["local_ml"]
    assert support["objective_net_return_pct"] == pytest.approx(0.2893123399)
    assert len(support["quant_family_summaries"]) == 2
    assert selection["selected"] is True
    assert selection["selected_side"] == side
    assert selection["selection_reason"] == "paper_training_entry"
    assert selection["production_permission"] is False
    assert competition[side]["evidence"] == [positive, negative]


def test_negative_objective_families_without_quality_contract_cannot_authorize_entry() -> None:
    competition = {
        "long": {
            "evidence": [
                _row("local_ml", raw=0.6, objective=-0.2),
                _row("timeseries", raw=0.8, objective=0.05),
            ]
        },
        "short": {
            "evidence": [
                _row("local_ml", raw=-0.6, objective=-0.9),
                _row("timeseries", raw=-0.8, objective=-1.0),
            ]
        },
    }
    support = assess_paper_model_trade_support(
        competition,
        [],
        "long",
        execution_cost_pct=0.1,
    )
    selection = select_normal_paper_trade_side({"long": support})
    assert selection["selected"] is False
    assert "direction_support_risk_adjusted_return_not_positive" in selection["blocking_reasons"]


def test_quality_observation_allows_positive_mean_with_negative_lcb() -> None:
    long_row = _row("local_ml", raw=0.45, objective=-0.20)
    long_row["paper_return_quality_governance"] = {
        "paper_execution_permission": False,
        "paper_execution_reason": "fee_after_return_lcb_not_positive",
        "paper_execution_blockers": ["fee_after_return_lcb_not_positive"],
        "paper_execution_evidence_source": "trusted_settlement",
        "paper_execution_evidence": {"sample_count": 0},
        "break_even_contract": {"return_lcb_above_zero": False},
    }
    support = assess_paper_model_trade_support(
        {
            "selected_horizon_minutes": 30.0,
            "horizon_cohort_selection": {"selected_horizon_minutes": 30.0},
            "long": {"evidence": [long_row]},
            "short": {"evidence": [_row("local_ml", raw=-0.2, objective=-0.4)]},
        },
        [],
        "long",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is True
    assert support["expected_net_return_pct"] == pytest.approx(0.35)
    assert support["objective_net_return_pct"] == pytest.approx(-0.30)
    assert support["paper_quality_observation_only"] is False
    assert support["blocking_reasons"] == []
    assert directional_entry_support_reasons(support, "long") == []


def test_current_execution_cost_replaces_stale_counterfactual_net_return() -> None:
    row = _row("local_ml", raw=0.45, objective=-0.2)
    row["expected_net_return_pct"] = -0.5
    support = assess_paper_model_trade_support(
        {
            "long": {"evidence": [row]},
            "short": {"evidence": [_row("local_ml", raw=-0.45, objective=-0.7)]},
        },
        [],
        "long",
        execution_cost_pct=0.1,
    )
    assert support["eligible"] is True
    assert support["expected_net_return_pct"] == pytest.approx(0.35)
    assert support["objective_net_return_pct"] == pytest.approx(-0.3)


def test_current_positive_lcb_overrides_stale_quality_observation_permission() -> None:
    long_row = _row("local_ml", raw=0.55, objective=0.35)
    long_row["paper_return_quality_governance"] = {
        "paper_execution_permission": False,
        "paper_execution_reason": "historical_quality_not_promoted",
        "paper_execution_blockers": ["historical_quality_not_promoted"],
        "paper_execution_evidence_source": "trusted_settlement",
        "paper_execution_evidence": {"sample_count": 0},
    }
    support = assess_paper_model_trade_support(
        {
            "selected_horizon_minutes": 30.0,
            "horizon_cohort_selection": {"selected_horizon_minutes": 30.0},
            "long": {"evidence": [long_row]},
            "short": {"evidence": [_row("local_ml", raw=-0.2, objective=-0.4)]},
        },
        [],
        "long",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is True
    assert support["current_edge_validated"] is True
    assert support["paper_quality_observation_only"] is False
    assert support["paper_quality_observation_reasons"] == ["historical_quality_not_promoted"]


def test_negative_lcb_quality_observation_does_not_leak_into_production_support() -> None:
    long_row = _row("local_ml", raw=0.45, objective=-0.20)
    long_row["paper_return_quality_governance"] = {
        "paper_execution_permission": False,
        "paper_execution_reason": "fee_after_return_lcb_not_positive",
        "paper_execution_blockers": ["fee_after_return_lcb_not_positive"],
    }
    support = assess_directional_entry_support(
        {
            "long": {"evidence": [long_row]},
            "short": {"evidence": [_row("local_ml", raw=-0.2, objective=-0.4)]},
        },
        [
            _opinion("trend", "long", source_group="llm:trend"),
            _opinion("momentum", "long", source_group="llm:momentum"),
            _opinion("risk", "hold", source_group="llm:risk"),
        ],
        "long",
        support_scope="governed_return_candidate",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is False
    assert support["quant_evidence_families"] == []
    assert "direction_support_quant_family_conflict" in support["blocking_reasons"]
    assert "direction_support_quant_evidence_missing" not in support["blocking_reasons"]
    assert support["production_permission"] is False


def test_quality_observation_still_rejects_high_loss_probability() -> None:
    long_row = _row("local_ml", raw=0.45, objective=-0.20)
    long_row["loss_probability"] = 0.61
    long_row["return_distribution_contract"] = {"tail_loss_probability": 0.61}
    long_row["paper_return_quality_governance"] = {
        "paper_execution_permission": False,
        "paper_execution_reason": "fee_after_return_lcb_not_positive",
        "paper_execution_blockers": ["fee_after_return_lcb_not_positive"],
    }
    support = assess_paper_model_trade_support(
        {
            "long": {"evidence": [long_row]},
            "short": {"evidence": [_row("local_ml", raw=-0.2, objective=-0.4)]},
        },
        [],
        "long",
        execution_cost_pct=0.1,
    )

    assert support["eligible"] is False
    assert (
        "direction_support_quality_observation_loss_probability_too_high"
        in support["blocking_reasons"]
    )
