from __future__ import annotations

import pytest

from services.microstructure_features import (
    DEFAULT_FUNDING_INTERVAL_MINUTES,
    MICROSTRUCTURE_FEATURE_KEYS,
    MICROSTRUCTURE_WINDOWS_MINUTES,
    microstructure_feature_values,
)


def _snapshot(
    *,
    bid5: float = 70.0,
    ask5: float = 30.0,
    bid60: float = 40.0,
    ask60: float = 60.0,
    buy15: float = 52.0,
    sell15: float = 48.0,
    count5: float = 100.0,
    count60: float = 1200.0,
    minutes_to_funding: float = 120.0,
    interval: float = 480.0,
    funding_rate: float = 0.0001,
) -> dict:
    return {
        "microstructure": {
            "windows": {
                "5": {
                    "bid_depth": bid5,
                    "ask_depth": ask5,
                    "buy_volume": 60.0,
                    "sell_volume": 40.0,
                    "trade_count": count5,
                },
                "15": {
                    "bid_depth": 55.0,
                    "ask_depth": 45.0,
                    "buy_volume": buy15,
                    "sell_volume": sell15,
                    "trade_count": 600.0,
                },
                "60": {
                    "bid_depth": bid60,
                    "ask_depth": ask60,
                    "buy_volume": 50.0,
                    "sell_volume": 50.0,
                    "trade_count": count60,
                },
            },
            "minutes_to_funding": minutes_to_funding,
            "funding_interval_minutes": interval,
            "funding_rate": funding_rate,
        }
    }


def test_every_window_is_shorter_than_the_decision_horizon() -> None:
    assert max(MICROSTRUCTURE_WINDOWS_MINUTES) == 60
    assert all(minutes <= 60 for minutes in MICROSTRUCTURE_WINDOWS_MINUTES)


def test_the_block_covers_book_flow_and_funding() -> None:
    values = microstructure_feature_values(_snapshot())
    assert set(values) == set(MICROSTRUCTURE_FEATURE_KEYS)
    assert values["microstructure_evidence_available"] == 1.0


def test_bid_heavy_book_reports_positive_imbalance() -> None:
    values = microstructure_feature_values(_snapshot())
    assert values["orderbook_imbalance_5m"] == pytest.approx(0.4)
    assert values["orderbook_imbalance_60m"] == pytest.approx(-0.2)
    # Support fading between the near and far window.
    assert values["orderbook_depth_slope_60m"] == pytest.approx(-0.6)


def test_aggressive_buying_reports_positive_flow_and_buy_ratio() -> None:
    values = microstructure_feature_values(_snapshot())
    assert values["order_flow_imbalance_5m"] == pytest.approx(0.2)
    assert values["order_flow_imbalance_15m"] == pytest.approx(0.04)
    assert values["taker_buy_ratio_15m"] == pytest.approx(0.52)


def test_trade_intensity_compares_the_last_five_minutes_to_the_hour() -> None:
    # 100 trades in 5 minutes is 20/min; 1200 in 60 minutes is 20/min.
    values = microstructure_feature_values(_snapshot())
    assert values["aggressive_trade_intensity_5m"] == pytest.approx(0.0)
    busy = microstructure_feature_values(_snapshot(count5=300.0))
    assert busy["aggressive_trade_intensity_5m"] == pytest.approx(2.0)


def test_funding_window_share_grows_towards_settlement() -> None:
    early = microstructure_feature_values(_snapshot(minutes_to_funding=0.0))
    late = microstructure_feature_values(_snapshot(minutes_to_funding=480.0))
    assert early["funding_settlement_window_share"] == pytest.approx(1.0)
    assert late["funding_settlement_window_share"] == pytest.approx(0.0)
    assert late["minutes_to_funding_settlement"] == pytest.approx(480.0)


def test_positive_funding_rate_means_longs_pay() -> None:
    values = microstructure_feature_values(_snapshot())
    assert values["funding_rate_pct_per_hour"] == pytest.approx(0.00125)
    negative = microstructure_feature_values(_snapshot(funding_rate=-0.0001))
    assert negative["funding_rate_pct_per_hour"] == pytest.approx(-0.00125)


def test_missing_windows_report_neutral_values_and_flag_absence() -> None:
    values = microstructure_feature_values({})
    assert set(values) == set(MICROSTRUCTURE_FEATURE_KEYS)
    assert all(value == 0.0 for value in values.values())
    assert values["microstructure_evidence_available"] == 0.0


def test_a_single_missing_window_downgrades_availability() -> None:
    snapshot = _snapshot()
    del snapshot["microstructure"]["windows"]["60"]
    values = microstructure_feature_values(snapshot)
    assert values["microstructure_evidence_available"] == 0.0
    # The windows that are present still report real values.
    assert values["orderbook_imbalance_5m"] == pytest.approx(0.4)
    assert values["orderbook_imbalance_60m"] == 0.0


def test_zero_depth_does_not_divide_by_zero() -> None:
    values = microstructure_feature_values(_snapshot(bid5=0.0, ask5=0.0))
    assert values["orderbook_imbalance_5m"] == 0.0
    assert values["microstructure_evidence_available"] == 0.0


def test_non_dict_input_is_neutral() -> None:
    values = microstructure_feature_values(None)  # type: ignore[arg-type]
    assert all(value == 0.0 for value in values.values())


def test_missing_interval_falls_back_to_the_default() -> None:
    snapshot = _snapshot(minutes_to_funding=240.0)
    del snapshot["microstructure"]["funding_interval_minutes"]
    values = microstructure_feature_values(snapshot)
    assert values["funding_settlement_window_share"] == pytest.approx(0.5)
    assert DEFAULT_FUNDING_INTERVAL_MINUTES == 480.0
