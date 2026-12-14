import pytest

from services.okx_entry_environment_compatibility import (
    assess_okx_entry_environment_compatibility,
    entry_instrument_definitively_unavailable,
    entry_instrument_unavailable_cache_ttl,
)


def _instrument(**overrides: str) -> dict[str, str]:
    row = {
        "instId": "BTC-USDT-SWAP",
        "uly": "BTC-USDT",
        "ctVal": "0.01",
        "ctMult": "1",
        "ctValCcy": "BTC",
        "settleCcy": "USDT",
        "ctType": "linear",
        "lotSz": "0.01",
        "minSz": "0.01",
        "tickSz": "0.1",
    }
    row.update(overrides)
    return row


def _ticker(price: str, **overrides: str) -> dict:
    return {"data": [{
        "instId": "BTC-USDT-SWAP",
        "last": price,
        "bidPx": price,
        "askPx": price,
        **overrides,
    }]}


def test_matching_live_and_execution_contract_is_compatible() -> None:
    result = assess_okx_entry_environment_compatibility(
        live_instrument=_instrument(),
        execution_instrument=_instrument(),
        live_ticker=_ticker("60000"),
        execution_ticker=_ticker("59950"),
    )

    assert result["compatible"] is True
    assert result["blockers"] == []
    assert result["price_drift_fraction"] < 0.01


def test_same_economic_contract_with_demo_underlying_alias_is_compatible() -> None:
    result = assess_okx_entry_environment_compatibility(
        live_instrument=_instrument(),
        execution_instrument=_instrument(uly="BTC1-USDT"),
        live_ticker=_ticker("60000"),
        execution_ticker=_ticker("60000"),
    )

    assert result["compatible"] is True
    assert result["blockers"] == []
    assert result["warnings"] == ["uly_alias_mismatch"]
    assert result["identity_alias_differences"] == ["uly_alias_mismatch"]


def test_contract_value_mismatch_remains_an_identity_blocker() -> None:
    result = assess_okx_entry_environment_compatibility(
        live_instrument=_instrument(),
        execution_instrument=_instrument(ctVal="1"),
        live_ticker=_ticker("60000"),
        execution_ticker=_ticker("60000"),
    )

    assert result["compatible"] is False
    assert "ctVal_mismatch" in result["blockers"]


def test_material_live_demo_price_divergence_is_blocked() -> None:
    result = assess_okx_entry_environment_compatibility(
        live_instrument=_instrument(),
        execution_instrument=_instrument(),
        live_ticker=_ticker("100"),
        execution_ticker=_ticker("97"),
    )

    assert result["compatible"] is False
    assert "environment_price_drift_exceeded" in result["blockers"]


@pytest.mark.parametrize("quote", [{"bidPx": ""}, {"bidSz": "0"}, {"askPx": "99"}])
def test_matching_last_trade_does_not_verify_an_incomplete_demo_quote(quote):
    result = assess_okx_entry_environment_compatibility(
        live_instrument=_instrument(),
        execution_instrument=_instrument(),
        live_ticker=_ticker("100"),
        execution_ticker=_ticker("100", **quote),
    )
    assert result["compatible"] is False
    assert result["blockers"] == ["execution_ticker_quote_incomplete"]
    assert entry_instrument_unavailable_cache_ttl({
        "reason": "okx_entry_live_execution_environment_incompatible",
        "environment_compatibility": result,
    }) == 60


def test_matching_last_trade_does_not_hide_a_divergent_executable_quote():
    result = assess_okx_entry_environment_compatibility(
        live_instrument=_instrument(),
        execution_instrument=_instrument(),
        live_ticker=_ticker("100", bidPx="99.99", askPx="100.01", ts="1795151372776"),
        execution_ticker=_ticker("100", bidPx="99.99", askPx="104", ts="1795151373366"),
    )
    assert result["compatible"] is False
    assert result["blockers"] == ["environment_executable_quote_drift_exceeded"]
    assert result["price_drift_fraction"] == 0
    assert result["quote_drift_fraction"]["ask"] > 0.01
    assert result["live_ticker_timestamp_ms"] == "1795151372776"
    assert result["execution_ticker_timestamp_ms"] == "1795151373366"
    assert entry_instrument_unavailable_cache_ttl({
        "reason": "okx_entry_live_execution_environment_incompatible",
        "environment_compatibility": result,
    }) == 60


def test_execution_step_differences_are_diagnostic_not_identity_blockers() -> None:
    result = assess_okx_entry_environment_compatibility(
        live_instrument=_instrument(lotSz="1", minSz="1", tickSz="0.1"),
        execution_instrument=_instrument(lotSz="0.1", minSz="0.1", tickSz="0.01"),
        live_ticker=_ticker("100"),
        execution_ticker=_ticker("100"),
    )

    assert result["compatible"] is True
    assert result["blockers"] == []
    assert result["operational_rule_differences"] == [
        "lotSz_mismatch",
        "minSz_mismatch",
        "tickSz_mismatch",
    ]


def test_missing_execution_fact_fails_closed() -> None:
    result = assess_okx_entry_environment_compatibility(
        live_instrument=_instrument(),
        execution_instrument={},
        live_ticker=_ticker("100"),
        execution_ticker={},
    )

    assert result["compatible"] is False
    assert "execution_instrument_missing" in result["blockers"]
    assert "environment_price_missing" in result["blockers"]


@pytest.mark.parametrize(
    ("facts", "definitive", "ttl"),
    [
        ({"error_code": "51001"}, True, 21600),
        ({"reason": "okx_private_entry_instrument_unavailable"}, True, 21600),
        (
            {
                "reason": "okx_pre_order_execution_market_unavailable",
                "environment_compatibility": {
                    "blockers": ["execution_market_unavailable"],
                },
            },
            True,
            21600,
        ),
        (
            {
                "reason": "okx_pre_order_execution_market_unavailable",
                "environment_compatibility": {
                    "blockers": ["execution_market_unavailable", "timeout"],
                },
            },
            False,
            None,
        ),
        (
            {
                "reason": "okx_pre_order_execution_market_unavailable",
                "environment_compatibility": {"blockers": "execution_market_unavailable"},
            },
            False,
            None,
        ),
        (
            {
                "reason": "okx_private_entry_instrument_temporarily_unverified",
                "error_code": "50001",
            },
            False,
            None,
        ),
        (
            {
                "reason": "okx_entry_live_execution_environment_incompatible",
                "environment_compatibility": {
                    "blockers": ["environment_price_drift_exceeded"],
                },
            },
            False,
            600,
        ),
        (
            {
                "reason": "okx_entry_live_execution_environment_incompatible",
                "environment_compatibility": {
                    "blockers": [
                        "environment_price_drift_exceeded",
                        "execution_instrument_missing",
                    ],
                },
            },
            False,
            60,
        ),
        (
            {
                "reason": "okx_entry_live_execution_environment_incompatible",
                "environment_compatibility": {"blockers": ["ctVal_mismatch"]},
            },
            False,
            60,
        ),
    ],
)
def test_negative_capability_cache_uses_one_retry_policy(facts, definitive, ttl) -> None:
    assert entry_instrument_definitively_unavailable(facts) is definitive
    assert entry_instrument_unavailable_cache_ttl(facts) == ttl


@pytest.mark.parametrize(
    ("mode", "available", "blockers", "expected"),
    [
        ("paper", False, ["ctVal_mismatch"], 3600),
        ("live", False, ["ctVal_mismatch"], 60),
        ("paper", None, ["ctVal_mismatch"], 60),
        ("paper", False, ["ctVal_mismatch", "execution_instrument_missing"], 60),
    ],
)
def test_only_confirmed_paper_face_value_mismatch_defers_reanalysis(
    mode, available, blockers, expected,
) -> None:
    facts = {
        "mode": mode,
        "available": available,
        "reason": "okx_entry_live_execution_environment_incompatible",
        "environment_compatibility": {"blockers": blockers},
    }
    assert entry_instrument_definitively_unavailable(facts) is False
    assert entry_instrument_unavailable_cache_ttl(facts) == expected
