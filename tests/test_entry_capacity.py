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

    assert policy.reason(
        "ensemble_trader",
        _decision("BTC/USDT"),
        positions,
        policy.empty_staged_counts(),
    ) is None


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
    count: int, *, side: str, notional: float | None, first: int = 0,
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
        _training_decision("NEW/USDT", Action.LONG), positions,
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
        _training_decision("NEW/USDT", Action.LONG), positions,
    )

    assert capacity["open_review_groups"] == 12
    assert capacity["passed"] is False
    assert capacity["block_reason"] == "paper_training_review_capacity_full"


def test_position_without_valuation_still_consumes_slot() -> None:
    policy = EntryCapacityPolicy(_normalize)
    positions = _training_positions(12, side="short", notional=None)

    capacity = policy.paper_training_review_capacity(
        _training_decision("NEW/USDT", Action.LONG), positions,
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
        _training_decision("NEW/USDT", Action.SHORT), positions,
    )
    long_capacity = policy.paper_training_review_capacity(
        _training_decision("NEW/USDT", Action.LONG), positions,
    )

    assert short_capacity["total_passed"] is True
    assert short_capacity["same_side_passed"] is False
    assert short_capacity["passed"] is False
    assert short_capacity["block_reason"] == "paper_training_same_side_capacity_full"
    assert long_capacity["passed"] is True
