from ai_brain.base_model import Action, DecisionOutput
from services.entry_capacity import EntryCapacityPolicy


def _decision(symbol: str = "BTC/USDT", action: Action = Action.LONG) -> DecisionOutput:
    return DecisionOutput(
        model_name="ensemble_trader",
        symbol=symbol,
        action=action,
        confidence=0.8,
        reasoning="entry",
        position_size_pct=0.03,
        raw_response={},
    )


def _normalize(symbol: object) -> str | None:
    return None if symbol is None else str(symbol).replace("/", "-").upper()


def test_unrelated_position_count_does_not_block_entry() -> None:
    policy = EntryCapacityPolicy(_normalize)
    positions = [
        {
            "model_name": "ensemble_trader",
            "symbol": f"ASSET-{index}/USDT",
            "side": "long",
        }
        for index in range(500)
    ]

    assert (
        policy.reason(
            "ensemble_trader",
            _decision("BTC/USDT"),
            positions,
            policy.empty_staged_counts(),
        )
        is None
    )


def test_existing_or_staged_symbol_blocks_duplicate_entry() -> None:
    policy = EntryCapacityPolicy(_normalize)
    staged = policy.empty_staged_counts()
    decision = _decision("BTC/USDT")

    existing_reason = policy.reason(
        "ensemble_trader",
        decision,
        [{"symbol": "BTC-USDT", "side": "short", "quantity": 1.0}],
        staged,
    )
    assert existing_reason is not None
    assert "已有未平仓仓位" in existing_reason

    policy.reserve_slot("ensemble_trader", decision, staged)
    staged_reason = policy.reason("ensemble_trader", decision, [], staged)
    assert staged_reason is not None
    assert "本轮已有待提交开仓" in staged_reason


def test_reservations_only_track_current_round_deduplication() -> None:
    policy = EntryCapacityPolicy(_normalize)
    staged = policy.empty_staged_counts()

    policy.reserve_slot("ensemble_trader", _decision("BTC/USDT"), staged)
    policy.reserve_slot("ensemble_trader", _decision("BTC/USDT"), staged)
    policy.reserve_slot("ensemble_trader", _decision("ETH/USDT"), staged)

    assert staged["model_totals"] == {"ensemble_trader": 2}
    assert staged["side_totals"] == {"long": 3}
    assert staged["symbol_side"] == {
        ("ensemble_trader", "BTC-USDT", "long"): 2,
        ("ensemble_trader", "ETH-USDT", "long"): 1,
    }

    policy.release_slot("ensemble_trader", _decision("BTC/USDT"), staged)
    assert staged["model_totals"] == {"ensemble_trader": 2}
    assert staged["side_totals"] == {"long": 2}


def _training_decision(symbol: str, action: Action) -> DecisionOutput:
    decision = _decision(symbol, action)
    decision.raw_response = {
        "normal_paper_trade": {"selection_reason": "paper_training_entry"},
    }
    return decision


def _training_positions(
    count: int,
    *,
    side: str,
    notional: float | None,
    first: int = 0,
) -> list[dict]:
    rows = []
    for index in range(first, first + count):
        row = {
            "model_name": "ensemble_trader",
            "symbol": f"ASSET{index}/USDT",
            "side": side,
            "quantity": 1.0,
        }
        if notional is not None:
            row["notional_usd"] = notional
        rows.append(row)
    return rows


def test_residual_position_below_review_floor_does_not_consume_slot() -> None:
    policy = EntryCapacityPolicy(_normalize)
    positions = [
        *_training_positions(11, side="short", notional=50.0),
        *_training_positions(1, side="short", notional=5.0, first=11),
    ]

    capacity = policy.paper_training_review_capacity(
        _training_decision("NEW/USDT", Action.LONG),
        positions,
    )

    assert capacity["open_review_groups"] == 11
    assert capacity["passed"] is True


def test_full_review_roster_still_blocks_new_training_entry() -> None:
    policy = EntryCapacityPolicy(_normalize)
    positions = [
        *_training_positions(6, side="short", notional=50.0),
        *_training_positions(6, side="long", notional=50.0, first=6),
    ]

    capacity = policy.paper_training_review_capacity(
        _training_decision("NEW/USDT", Action.LONG),
        positions,
    )

    assert capacity["open_review_groups"] == 12
    assert capacity["passed"] is False
    assert capacity["block_reason"] == "paper_training_review_capacity_full"


def test_position_without_valuation_still_consumes_slot() -> None:
    policy = EntryCapacityPolicy(_normalize)
    positions = _training_positions(12, side="short", notional=None)

    capacity = policy.paper_training_review_capacity(
        _training_decision("NEW/USDT", Action.LONG),
        positions,
    )

    assert capacity["open_review_groups"] == 12
    assert capacity["passed"] is False


def test_same_side_training_positions_are_capped_below_total_limit() -> None:
    policy = EntryCapacityPolicy(_normalize)
    positions = [
        *_training_positions(8, side="short", notional=50.0),
        *_training_positions(2, side="long", notional=50.0, first=8),
    ]

    short_capacity = policy.paper_training_review_capacity(
        _training_decision("NEW/USDT", Action.SHORT),
        positions,
    )
    long_capacity = policy.paper_training_review_capacity(
        _training_decision("NEW/USDT", Action.LONG),
        positions,
    )

    assert short_capacity["total_passed"] is True
    assert short_capacity["same_side_passed"] is False
    assert short_capacity["passed"] is False
    assert short_capacity["block_reason"] == "paper_training_same_side_capacity_full"
    assert long_capacity["passed"] is True


def _loss_window_decision(
    count: int,
    *,
    profit: float = 8.0,
    available: bool = True,
    include_evidence: bool = True,
):
    from services.entry_direction_support import _recent_side_loss_guard

    decision = _training_decision("NEW/USDT", Action.SHORT)
    strategy = {
        "strategy_context_performance": {
            "available": available,
            "status": "fresh",
            "source": "background_performance_snapshot",
        },
        "side_performance_multiday": {
            "short": {
                "count": count,
                "profit": profit,
                "loss": 10.0,
                "pnl": profit - 10.0,
                "profile_scope": "side",
            },
        },
    }
    guard = _recent_side_loss_guard(strategy, "short", decision.symbol)
    if not include_evidence:
        guard["side_evidence_complete"] = False
    decision.raw_response["normal_paper_trade"]["recent_side_loss_guard"] = guard
    return decision


def test_losing_side_reserves_last_sample_for_one_open_or_pending_entry() -> None:
    policy = EntryCapacityPolicy(_normalize)
    decision = _loss_window_decision(29, profit=9.0)
    assert not decision.raw_response["normal_paper_trade"]["recent_side_loss_guard"]["blocked"]
    other_side = _training_positions(1, side="long", notional=50.0)
    reducing = {"symbol": "ASSET0/USDT", "side": "sell", "reduceOnly": True}
    first = policy.paper_training_review_capacity(decision, other_side, pending_orders=[reducing])
    assert first["passed"] is True
    assert first["training_same_side_limit"] == 1
    assert first["side_loss_guard_limited"] is True
    for positions, orders in [
        (_training_positions(1, side="short", notional=50.0), []),
        ([], [{"symbol": "ALT/USDT", "side": "sell"}]),
    ]:
        full = policy.paper_training_review_capacity(decision, positions, pending_orders=orders)
        assert full["block_reason"] == "paper_training_same_side_capacity_full"
        assert full["passed"] is False
    assert (
        policy.paper_training_review_capacity(_loss_window_decision(29, profit=9.01), [])[
            "training_same_side_limit"
        ]
        == 8
    )
    assert policy.paper_training_review_capacity(decision, [])["passed"] is True


def test_losing_training_side_cannot_overshoot_pause_with_a_batch() -> None:
    policy = EntryCapacityPolicy(_normalize)
    decision = _loss_window_decision(28, profit=0.0)
    assert decision.raw_response["normal_paper_trade"]["recent_side_loss_guard"]["blocked"] is False
    positions = _training_positions(1, side="short", notional=50.0)
    assert policy.paper_training_review_capacity(decision, positions)["passed"] is True
    pending = [{"symbol": "ALT/USDT", "side": "sell"}]
    full = policy.paper_training_review_capacity(decision, positions, pending_orders=pending)
    assert full["side_loss_guard_limited"] is True
    assert full["side_loss_sample_count"] == 28
    assert full["side_loss_fee_after_pnl_usdt"] == -10.0
    assert full["side_loss_profit_factor"] == 0.0
    assert full["passed"] is False
    paused = policy.paper_training_review_capacity(_loss_window_decision(30), [])
    assert paused["training_same_side_limit"] == 0
    assert paused["passed"] is False


def test_training_limit_unchanged_without_trusted_significant_same_side_loss() -> None:
    policy = EntryCapacityPolicy(_normalize)
    positions = _training_positions(7, side="short", notional=50.0)
    for decision in (
        _loss_window_decision(22),
        _loss_window_decision(29, available=False),
        _loss_window_decision(29, profit=9.01),
        _loss_window_decision(29, profit=12.0),
        _loss_window_decision(29, include_evidence=False),
    ):
        capacity = policy.paper_training_review_capacity(decision, positions)
        assert capacity["training_same_side_limit"] == 8
        assert capacity["passed"] is True
    validated = _loss_window_decision(29)
    validated.raw_response["normal_paper_trade"]["selection_reason"] = "validated_edge"
    assert policy.paper_training_review_capacity(validated, positions) is None
