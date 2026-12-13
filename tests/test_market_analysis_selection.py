from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from services.market_analysis_selection import MarketAnalysisSelectionPolicy
from services.trading_params import MarketAnalysisSelectionParams


def _feature(
    symbol: str,
    score: float,
    *,
    price: float = 100.0,
    volume_ratio: float = 1.5,
    adx: float = 25.0,
    returns_5: float = 0.002,
    volatility: float = 0.001,
) -> SimpleNamespace:
    return SimpleNamespace(
        symbol=symbol,
        score=score,
        current_price=price,
        entry_activity_volume_ratio=volume_ratio,
        adx_14=adx,
        returns_5=returns_5,
        volatility_20=volatility,
    )


def _policy(**overrides) -> MarketAnalysisSelectionPolicy:
    params = MarketAnalysisSelectionParams(**overrides)
    return MarketAnalysisSelectionPolicy(
        normalize_symbol=lambda value: str(value or "").upper(),
        advantage_scorer=lambda feature: float(feature.score),
        params=params,
    )


def test_fresh_candidates_keep_advantage_order() -> None:
    policy = _policy()
    candidates = {
        "BTC/USDT": _feature("BTC/USDT", 10.0),
        "ETH/USDT": _feature("ETH/USDT", 9.0),
        "SOL/USDT": _feature("SOL/USDT", 8.0),
        "DOGE/USDT": _feature("DOGE/USDT", 7.0),
    }

    result = policy.select(candidates, 3, now=datetime(2026, 7, 21, tzinfo=UTC))

    assert list(result.selected) == ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    assert result.diagnostics["coverage_configured_slots"] == 1
    assert result.diagnostics["coverage_selected_symbols"] == ["SOL/USDT"]
    assert result.diagnostics["advantage_selected_symbols"] == ["BTC/USDT", "ETH/USDT"]
    assert result.diagnostics["recent_unchanged_candidate_count"] == 0
    assert result.diagnostics["is_entry_gate"] is False


def test_execution_verified_candidates_survive_score_and_coverage_reranking() -> None:
    policy = _policy()
    candidates = {
        "PI/USDT": _feature("PI/USDT", 100.0),
        "LUNA/USDT": _feature("LUNA/USDT", 90.0),
        "BTC/USDT": _feature("BTC/USDT", 10.0),
        "ETH/USDT": _feature("ETH/USDT", 9.0),
    }

    result = policy.select(
        candidates,
        2,
        execution_verified_symbols={"BTC/USDT", "ETH/USDT"},
    )

    assert list(result.selected) == ["BTC/USDT", "ETH/USDT"]
    assert result.diagnostics["execution_verified_selected_count"] == 2
    assert result.diagnostics["coverage_selected_symbols"] == ["ETH/USDT"]
    assert result.diagnostics["is_entry_gate"] is False


def test_incomplete_indicator_candidates_do_not_fill_analysis_shortlist() -> None:
    policy = _policy()
    fallback = _feature("FALLBACK/USDT", 100.0)
    fallback.indicator_snapshot_available = False
    result = policy.select(
        {
            "FALLBACK/USDT": fallback,
            "BTC/USDT": _feature("BTC/USDT", 10.0),
            "ETH/USDT": _feature("ETH/USDT", 9.0),
        },
        2,
    )

    # The fallback row is explicitly incomplete; complete rows remain
    # eligible even when their score is lower.
    assert list(result.selected) == ["BTC/USDT", "ETH/USDT"]
    assert result.diagnostics["analysis_snapshot_ready_candidate_count"] == 2
    assert result.diagnostics["analysis_snapshot_unready_symbols"] == ["FALLBACK/USDT"]
    assert result.diagnostics["analysis_snapshot_ready_selected_count"] == 2


def test_all_incomplete_indicator_candidates_underfill_without_analysis_calls() -> None:
    policy = _policy()
    candidates = {
        symbol: _feature(symbol, score)
        for symbol, score in (("A/USDT", 10.0), ("B/USDT", 9.0))
    }
    for feature in candidates.values():
        feature.indicator_snapshot_available = False

    result = policy.select(candidates, 2)

    assert result.selected == {}
    assert result.diagnostics["underfill_reason"] == "indicator_snapshot_unavailable"
    assert result.diagnostics["analysis_snapshot_ready_candidate_count"] == 0
    assert result.diagnostics["analysis_snapshot_unready_candidate_count"] == 2


def test_execution_priority_preserves_cooldown_and_observation_fallback() -> None:
    now = datetime(2026, 10, 15, tzinfo=UTC)
    policy = _policy()
    btc = _feature("BTC/USDT", 10.0)
    policy.remember("BTC/USDT", btc, observed_at=now - timedelta(seconds=30))

    result = policy.select(
        {"BTC/USDT": btc, "ETH/USDT": _feature("ETH/USDT", 9.0)},
        2,
        now=now,
        execution_verified_symbols={"BTC/USDT"},
    )

    assert list(result.selected) == ["ETH/USDT"]
    assert result.diagnostics["cooldown_excluded_symbols"] == ["BTC/USDT"]
    assert result.diagnostics["execution_verified_selected_count"] == 0


def test_unchanged_recent_candidates_are_excluded_when_fresh_alternatives_exist() -> None:
    now = datetime(2026, 7, 21, 1, 0, tzinfo=UTC)
    policy = _policy(unchanged_repeat_penalty_ratio=0.35)
    repeated = _feature("BTC/USDT", 20.0)
    policy.remember("BTC/USDT", repeated, observed_at=now - timedelta(seconds=30))
    candidates = {
        "BTC/USDT": repeated,
        "ETH/USDT": _feature("ETH/USDT", 9.0),
        "SOL/USDT": _feature("SOL/USDT", 8.0),
        "DOGE/USDT": _feature("DOGE/USDT", 7.0),
    }

    result = policy.select(candidates, 3, now=now)

    assert list(result.selected) == ["ETH/USDT", "SOL/USDT", "DOGE/USDT"]
    btc = next(
        row for row in result.diagnostics["candidate_sample"] if row["symbol"] == "BTC/USDT"
    )
    assert btc["selection_status"] == "recent_unchanged_cooldown"
    assert btc["repeat_penalty"] == 7.0
    assert btc["evaluation_score"] == 13.0
    assert result.diagnostics["cooldown_excluded_symbols"] == ["BTC/USDT"]


def test_coverage_capacity_replaces_lower_value_unchanged_repeat() -> None:
    now = datetime(2026, 7, 21, 1, 0, tzinfo=UTC)
    policy = _policy(unchanged_repeat_penalty_ratio=0.35)
    repeated = {
        "BTC/USDT": _feature("BTC/USDT", 10.0),
        "ETH/USDT": _feature("ETH/USDT", 9.0),
    }
    for symbol, feature in repeated.items():
        policy.remember(symbol, feature, observed_at=now - timedelta(seconds=30))
    candidates = {
        **repeated,
        "SOL/USDT": _feature("SOL/USDT", 8.0),
        "DOGE/USDT": _feature("DOGE/USDT", 7.0),
    }

    result = policy.select(candidates, 3, now=now)

    assert list(result.selected) == ["SOL/USDT", "DOGE/USDT"]
    assert result.diagnostics["coverage_selected_symbols"] == ["DOGE/USDT"]
    assert result.diagnostics["advantage_selected_symbols"] == ["SOL/USDT"]
    assert result.diagnostics["skipped_symbols"] == ["BTC/USDT", "ETH/USDT"]
    assert result.diagnostics["recent_unchanged_candidate_count"] == 2


def test_material_market_change_does_not_bypass_strict_cooldown() -> None:
    now = datetime(2026, 7, 21, 1, 0, tzinfo=UTC)
    policy = _policy(material_price_change_ratio=0.003)
    policy.remember(
        "BTC/USDT",
        _feature("BTC/USDT", 10.0, price=100.0),
        observed_at=now - timedelta(seconds=30),
    )
    changed = _feature("BTC/USDT", 10.0, price=100.5)

    result = policy.select(
        {"BTC/USDT": changed},
        1,
        now=now,
    )

    assert list(result.selected) == []
    candidate = result.diagnostics["candidate_sample"][0]
    assert candidate["symbol"] == "BTC/USDT"
    assert candidate["selection_status"] == "recent_material_change_cooldown"
    assert candidate["repeat_penalty"] == 2.5
    assert candidate["repeat_penalty_ratio"] == 0.25
    assert candidate["evaluation_score"] == 7.5
    assert candidate["material_change_reasons"][0]["feature"] == "current_price"
    assert result.diagnostics["cooldown_excluded_symbols"] == ["BTC/USDT"]
    assert result.diagnostics["cooldown_fill_symbols"] == []
    assert result.diagnostics["underfill_reason"] == "all_candidates_in_cooldown"
    assert result.diagnostics["recent_material_change_count"] == 1


def test_overdue_coverage_displaces_a_recent_repeat_without_changing_entry_permission() -> None:
    now = datetime(2026, 7, 21, 1, 0, tzinfo=UTC)
    policy = _policy(
        unchanged_repeat_penalty_ratio=0.2,
        coverage_target_seconds=30 * 60,
    )
    recent_btc = _feature("BTC/USDT", 10.0)
    recent_eth = _feature("ETH/USDT", 9.0)
    overdue_sol = _feature("SOL/USDT", 2.0)
    policy.remember("BTC/USDT", recent_btc, observed_at=now - timedelta(seconds=119))
    policy.remember("ETH/USDT", recent_eth, observed_at=now - timedelta(seconds=119))
    policy.remember("SOL/USDT", overdue_sol, observed_at=now - timedelta(minutes=40))

    result = policy.select(
        {
            "BTC/USDT": recent_btc,
            "ETH/USDT": recent_eth,
            "SOL/USDT": overdue_sol,
        },
        2,
        now=now,
    )

    assert list(result.selected) == ["SOL/USDT"]
    assert result.diagnostics["coverage_selected_symbols"] == ["SOL/USDT"]
    assert result.diagnostics["coverage_due_symbols"] == ["SOL/USDT"]
    assert result.diagnostics["coverage_due_unselected_count"] == 0
    assert result.diagnostics["coverage_due_unselected_symbols"] == []
    assert result.diagnostics["oldest_completed_analysis_age_seconds"] == 40 * 60
    assert result.diagnostics["is_entry_gate"] is False
    assert "ETH/USDT" in result.diagnostics["skipped_symbols"]


def test_single_slot_rounds_periodically_cover_overdue_candidate() -> None:
    now = datetime(2026, 7, 21, 1, 0, tzinfo=UTC)
    policy = _policy(
        single_slot_coverage_interval=3,
        coverage_target_seconds=30 * 60,
        unchanged_repeat_penalty_ratio=0.2,
    )
    btc = _feature("BTC/USDT", 10.0)
    sol = _feature("SOL/USDT", 2.0)
    policy.remember("BTC/USDT", btc, observed_at=now - timedelta(seconds=119))
    candidates = {"BTC/USDT": btc, "SOL/USDT": sol}

    first = policy.select(candidates, 1, now=now)
    second = policy.select(candidates, 1, now=now)
    third = policy.select(candidates, 1, now=now)

    assert list(first.selected) == ["SOL/USDT"]
    assert list(second.selected) == ["SOL/USDT"]
    assert list(third.selected) == ["SOL/USDT"]
    assert first.diagnostics["coverage_due_unselected_symbols"] == []
    assert third.diagnostics["coverage_selected_symbols"] == ["SOL/USDT"]


def test_unchanged_candidate_is_eligible_at_analysis_cooldown_deadline() -> None:
    now = datetime(2026, 7, 21, 1, 0, tzinfo=UTC)
    policy = _policy(cooldown_seconds=120)
    btc = _feature("BTC/USDT", 10.0)
    policy.remember("BTC/USDT", btc, observed_at=now - timedelta(seconds=120))
    candidates = {"BTC/USDT": btc}
    assert not policy.select(candidates, 1, now=now - timedelta(seconds=1)).selected
    assert list(policy.select(candidates, 1, now=now).selected) == ["BTC/USDT"]


def test_all_recent_unchanged_candidates_are_strictly_excluded() -> None:
    now = datetime(2026, 7, 21, 1, 0, tzinfo=UTC)
    policy = _policy()
    candidates = {
        "BTC/USDT": _feature("BTC/USDT", 10.0),
        "ETH/USDT": _feature("ETH/USDT", 9.0),
    }
    for symbol, feature in candidates.items():
        policy.remember(symbol, feature, observed_at=now - timedelta(seconds=30))

    result = policy.select(candidates, 2, now=now)

    assert list(result.selected) == []
    assert result.diagnostics["selected_count"] == 0
    assert result.diagnostics["cooldown_excluded_symbols"] == ["BTC/USDT", "ETH/USDT"]
    assert result.diagnostics["cooldown_underfilled"] is True
    assert result.diagnostics["cooldown_fill_symbols"] == []
    assert result.diagnostics["underfill_reason"] == "all_candidates_in_cooldown"
    assert result.diagnostics["skipped_count"] == 2


def test_recent_unchanged_candidate_cannot_fill_budget_over_fresh_candidate() -> None:
    now = datetime(2026, 7, 21, 1, 0, tzinfo=UTC)
    policy = _policy()
    repeated = _feature("BTC/USDT", 100.0)
    policy.remember("BTC/USDT", repeated, observed_at=now - timedelta(seconds=30))

    result = policy.select(
        {
            "BTC/USDT": repeated,
            "ETH/USDT": _feature("ETH/USDT", 1.0),
        },
        2,
        now=now,
    )

    assert list(result.selected) == ["ETH/USDT"]
    assert result.diagnostics["cooldown_excluded_symbols"] == ["BTC/USDT"]
    assert result.diagnostics["cooldown_underfilled"] is True
    assert result.diagnostics["cooldown_fill_symbols"] == []


def test_candidate_pool_expands_before_final_expert_limit() -> None:
    policy = _policy(candidate_pool_multiplier=3)

    assert policy.candidate_pool_limit(3, 20) == 12
    assert policy.candidate_pool_limit(3, 5) == 5
    assert policy.candidate_pool_limit(0, 20) == 0


def test_coverage_backlog_reserves_two_slots_for_final_limit_three() -> None:
    now = datetime(2026, 7, 21, 1, 0, tzinfo=UTC)
    policy = _policy(coverage_target_seconds=30 * 60)
    old_a = _feature("SOL/USDT", 2.0)
    old_b = _feature("XRP/USDT", 1.0)
    fresh = _feature("BTC/USDT", 10.0)
    policy.remember("SOL/USDT", old_a, observed_at=now - timedelta(minutes=45))
    policy.remember("XRP/USDT", old_b, observed_at=now - timedelta(minutes=40))
    policy.remember("BTC/USDT", fresh, observed_at=now - timedelta(minutes=2))

    result = policy.select(
        {"BTC/USDT": fresh, "SOL/USDT": old_a, "XRP/USDT": old_b},
        3,
        now=now,
    )

    assert result.diagnostics["coverage_selected_symbols"] == ["SOL/USDT", "XRP/USDT"]
    assert result.diagnostics["coverage_due_unselected_symbols"] == []


def test_coverage_priority_orders_overdue_candidates_before_discovery() -> None:
    now = datetime(2026, 7, 21, 1, 0, tzinfo=UTC)
    policy = _policy(coverage_target_seconds=30 * 60)
    recent = _feature("BTC/USDT", 10.0)
    overdue = _feature("SOL/USDT", 2.0)
    never_analyzed = _feature("XRP/USDT", 1.0)
    policy.remember("BTC/USDT", recent, observed_at=now - timedelta(minutes=2))
    policy.remember("SOL/USDT", overdue, observed_at=now - timedelta(minutes=45))

    priority = policy.coverage_priority_symbols(
        {
            "BTC/USDT": recent,
            "XRP/USDT": never_analyzed,
            "SOL/USDT": overdue,
        },
        now=now,
    )

    assert priority == ["SOL/USDT", "XRP/USDT"]
