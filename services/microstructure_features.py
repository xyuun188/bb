"""Sub-hour microstructure features for the shared v6 feature row.

The strategy's main horizon is far longer than the price noise it trades
through, so most of the information that decides whether an entry is worth its
fee lives inside the last hour: which side of the book is thicker, whether
aggressors are leaning one way, and how close the next funding settlement is.

The block is deliberately small and honest. Every value is derived from an
explicit per-window input; when the evidence for a window is absent the feature
is 0.0 and ``microstructure_evidence_available`` reports 0.0 rather than
inventing a neutral-looking but false observation. Neutral defaults keep a
model trained with real windows usable on a snapshot that lacks them, and the
availability flag lets training drop those rows.
"""

from __future__ import annotations

from typing import Any

MICROSTRUCTURE_FEATURE_VERSION = "2026-11-29.microstructure-60m.v1"

# Every window is strictly shorter than the 60 minute decision horizon.
MICROSTRUCTURE_WINDOWS_MINUTES = (5, 15, 60)

MICROSTRUCTURE_FEATURE_KEYS = (
    "orderbook_imbalance_5m",
    "orderbook_imbalance_15m",
    "orderbook_imbalance_60m",
    "orderbook_depth_slope_60m",
    "order_flow_imbalance_5m",
    "order_flow_imbalance_15m",
    "taker_buy_ratio_15m",
    "aggressive_trade_intensity_5m",
    "minutes_to_funding_settlement",
    "funding_settlement_window_share",
    "funding_rate_pct_per_hour",
    "microstructure_evidence_available",
)

DEFAULT_FUNDING_INTERVAL_MINUTES = 480.0


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number else default


def _clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _window_source(snapshot: dict[str, Any]) -> dict[str, Any]:
    micro = snapshot.get("microstructure")
    if isinstance(micro, dict):
        windows = micro.get("windows")
        if isinstance(windows, dict):
            return windows
    windows = snapshot.get("microstructure_windows")
    return windows if isinstance(windows, dict) else {}


def _window_entry(windows: dict[str, Any], minutes: int) -> dict[str, Any]:
    entry = windows.get(str(minutes))
    if entry is None:
        entry = windows.get(minutes)
    return entry if isinstance(entry, dict) else {}


def _imbalance(entry: dict[str, Any], field_bid: str, field_ask: str) -> float | None:
    bid = _safe_float(entry.get(field_bid), 0.0)
    ask = _safe_float(entry.get(field_ask), 0.0)
    total = bid + ask
    if total <= 0.0:
        return None
    return _clamp((bid - ask) / total)


def _flow_imbalance(entry: dict[str, Any]) -> float | None:
    buy = _safe_float(entry.get("buy_volume"), 0.0)
    sell = _safe_float(entry.get("sell_volume"), 0.0)
    total = buy + sell
    if total <= 0.0:
        return None
    return _clamp((buy - sell) / total)


def microstructure_feature_values(snapshot: dict[str, Any]) -> dict[str, float]:
    """Compute the sub-hour microstructure block from a decision snapshot.

    Reads ``snapshot["microstructure"]`` (or ``microstructure_windows``) with
    one entry per window keyed by minutes. Book depths use ``bid_depth`` and
    ``ask_depth``; aggressive flow uses ``buy_volume``/``sell_volume`` and
    ``trade_count``. Funding window inputs live beside the windows as
    ``minutes_to_funding`` and ``funding_interval_minutes``/``funding_rate``.
    """

    if not isinstance(snapshot, dict):
        return {key: 0.0 for key in MICROSTRUCTURE_FEATURE_KEYS}

    micro = snapshot.get("microstructure")
    micro = micro if isinstance(micro, dict) else {}
    windows = _window_source(snapshot)

    values = {key: 0.0 for key in MICROSTRUCTURE_FEATURE_KEYS}
    complete = True

    imbalance_by_window: dict[int, float] = {}
    for minutes in MICROSTRUCTURE_WINDOWS_MINUTES:
        entry = _window_entry(windows, minutes)
        imbalance = _imbalance(entry, "bid_depth", "ask_depth")
        if imbalance is None:
            complete = False
            continue
        imbalance_by_window[minutes] = imbalance
        values[f"orderbook_imbalance_{minutes}m"] = round(imbalance, 8)

    if 5 in imbalance_by_window and 60 in imbalance_by_window:
        # Positive means the far window is thicker on the bid than the near
        # one: support building rather than fading.
        values["orderbook_depth_slope_60m"] = round(
            _clamp(imbalance_by_window[60] - imbalance_by_window[5]), 8
        )

    for minutes in (5, 15):
        flow = _flow_imbalance(_window_entry(windows, minutes))
        if flow is not None:
            values[f"order_flow_imbalance_{minutes}m"] = round(flow, 8)
        else:
            complete = False

    entry_15 = _window_entry(windows, 15)
    buy_volume = _safe_float(entry_15.get("buy_volume"), 0.0)
    sell_volume = _safe_float(entry_15.get("sell_volume"), 0.0)
    if buy_volume + sell_volume > 0.0:
        values["taker_buy_ratio_15m"] = round(
            _clamp(buy_volume / (buy_volume + sell_volume), 0.0, 1.0), 8
        )

    count_5 = _safe_float(_window_entry(windows, 5).get("trade_count"), 0.0)
    count_60 = _safe_float(_window_entry(windows, 60).get("trade_count"), 0.0)
    if count_5 > 0.0 and count_60 > 0.0:
        # Trades per minute in the last 5 minutes relative to the hour average.
        recent_rate = count_5 / 5.0
        baseline_rate = count_60 / 60.0
        values["aggressive_trade_intensity_5m"] = round(
            _clamp(recent_rate / baseline_rate - 1.0, -1.0, 5.0), 8
        )

    interval = _safe_float(
        micro.get(
            "funding_interval_minutes",
            snapshot.get("funding_interval_minutes"),
        ),
        DEFAULT_FUNDING_INTERVAL_MINUTES,
    )
    interval = interval if interval > 0.0 else DEFAULT_FUNDING_INTERVAL_MINUTES
    minutes_to_funding = _safe_float(
        micro.get("minutes_to_funding", snapshot.get("minutes_to_funding")),
        -1.0,
    )
    if minutes_to_funding >= 0.0:
        bounded = min(minutes_to_funding, interval)
        values["minutes_to_funding_settlement"] = round(bounded, 8)
        # 1.0 at the settlement boundary, 0.0 immediately after one settles.
        values["funding_settlement_window_share"] = round(
            _clamp(1.0 - bounded / interval, 0.0, 1.0), 8
        )
    else:
        complete = False

    funding_rate = _safe_float(
        micro.get("funding_rate", snapshot.get("funding_rate")),
        0.0,
    )
    if funding_rate != 0.0:
        # Positive means longs pay shorts at the next settlement.
        values["funding_rate_pct_per_hour"] = round(funding_rate * 100.0 * (60.0 / interval), 8)

    values["microstructure_evidence_available"] = 1.0 if complete else 0.0
    return values
