"""Paper training loss feedback from completed OKX lifecycles."""

import re
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from math import isclose, isfinite

from sqlalchemy import and_, or_

WINDOW = timedelta(days=1)
MIN_LIFECYCLES = 4
ROW_LIMIT = 500
# Cross-symbol loss feedback starts at the take-profit lock fix.  Before it,
# a gain of one stop distance closed 93% of a training position, which capped
# every payoff near 1:1 and left 39 shorts net -13.86 USDT in one day.  Those
# settlements stayed inside the one-day window and kept blocking the very
# entries that would show whether the fixed exit policy earns, so the window
# could never turn positive.  Settlements closed before this instant are not
# evidence about the current exit policy.  Losses closed after it still block
# exactly as before, and the per-instrument guard is unchanged.
TAKE_PROFIT_LOCK_FIX_DEPLOYED_AT = datetime(2026, 12, 9, 7, 16, 40, tzinfo=UTC)
# The lock fix above was followed by a take-profit distance fix: training
# targets were exactly one stop distance away, which still capped every
# payoff at 1:1.  Positions opened before this instant were opened under the
# 1:1 target even when they closed later, so their settlements are not
# evidence about the 1.5R target.  Live shape: seven shorts opened between
# 12:26 and 12:37 UTC (before the 14:31 deploy) closed after it, net -12.16
# USDT, and froze every new short while no position had yet been opened
# under the new target.  The window is therefore bounded by the OPEN time.
TAKE_PROFIT_DISTANCE_FIX_DEPLOYED_AT = datetime(2026, 12, 9, 14, 31, tzinfo=UTC)
CROSS_SYMBOL_WINDOW_START = max(
    TAKE_PROFIT_LOCK_FIX_DEPLOYED_AT, TAKE_PROFIT_DISTANCE_FIX_DEPLOYED_AT
)
_REGISTRY_VERSION = re.compile(r"(?P<created>\d{8}T\d{12}Z)-[0-9a-f]{8}")


def _risk_tier(risk_fraction_cap):
    """Bucket the persisted single-trade risk cap of a training entry.

    A training stop risks a fixed fraction of equity, so the realized PnL of
    a training fill scales with the budget it was sized under.  Settlements
    taken under a different budget are not evidence about the current one:
    mixing a former larger budget's losses into the current cohort kept the
    channel blocked until those old samples aged out.  Rows without a
    persisted cap fall into their own bucket and never block a
    budget-specific cohort.
    """

    try:
        cap = float(risk_fraction_cap)
    except (TypeError, ValueError):
        return "cap_unknown"
    if not isfinite(cap) or cap <= 0.0:
        return "cap_unknown"
    return f"cap{cap:.8g}"


def _key(version, side, horizon, family="local_ml", risk_fraction_cap=None):
    try:
        minutes = float(horizon)
    except (TypeError, ValueError):
        return None
    if (
        family not in {"local_ml", "local_ai_tools"}
        or not isinstance(version, str)
        or not version.strip()
        or "|" in version
        or side not in {"long", "short"}
        or not isfinite(minutes)
        or minutes <= 0
    ):
        return None
    prefix = "local_ai_tools|" if family == "local_ai_tools" else ""
    return f"{prefix}{version}|{side}|{minutes:g}|{_risk_tier(risk_fraction_cap)}"


def build_training_profiles(rows, *, now):
    groups = defaultdict(dict)
    for row in rows:
        key = _key(
            row["version"],
            row["side"],
            row["horizon"],
            row.get("family", "local_ml"),
            row.get("risk_fraction_cap"),
        )
        if (
            key
            and row["symbol"]
            and now - WINDOW < row["closed"] <= now
            # The exit policy is fixed when a position is OPENED.  A position
            # opened before the fix closed under the old target even when it
            # closed afterwards, so it must not judge the current policy.
            and (row.get("opened") or row["closed"]) >= CROSS_SYMBOL_WINDOW_START
            and row["pnl"] is not None
            and isfinite(row["pnl"])
        ):
            groups[key][row["id"]] = row
    profiles = {}
    for key, unique in groups.items():
        by_symbol = defaultdict(float)
        for row in unique.values():
            by_symbol[row["symbol"]] += row["pnl"]
        profiles[key] = {
            "sample_count": len(unique),
            "symbol_count": len(by_symbol),
            "losing_symbols": sum(pnl < 0 for pnl in by_symbol.values()),
            "net_usdt": sum(by_symbol.values()),
        }
    return {
        "status": "complete",
        "as_of": now.isoformat(),
        "window_start": max(now - WINDOW, CROSS_SYMBOL_WINDOW_START).isoformat(),
        "profiles": profiles,
    }


def _cross_symbol_loss(row):
    # A majority vote can hide losses when a few losers outweigh more small wins.
    return (
        row.get("sample_count", 0) >= MIN_LIFECYCLES
        and row["net_usdt"] < 0
        and row["losing_symbols"] >= 2
    )


def _latest_established_profile(profiles, *, side, horizon, family, risk_tier, before=None):
    prefix = "local_ai_tools|" if family == "local_ai_tools" else ""
    suffix = f"|{side}|{float(horizon):g}|{risk_tier}"
    established = []
    for key, row in profiles.items():
        if not key.startswith(prefix) or not key.endswith(suffix):
            continue
        artifact = _REGISTRY_VERSION.fullmatch(key[len(prefix) : -len(suffix)])
        if (
            artifact
            and (before is None or artifact["created"] < before)
            and row.get("sample_count", 0) >= MIN_LIFECYCLES
        ):
            established.append(key)
    return max(established, default=None)


def training_feedback(
    snapshot, *, version, side, horizon, family="local_ml", risk_fraction_cap=None
):
    risk_tier = _risk_tier(risk_fraction_cap)
    key = _key(version, side, horizon, family, risk_fraction_cap)
    available = bool(
        key
        and snapshot
        and snapshot.get("status") == "complete"
        and isinstance(snapshot.get("profiles"), dict)
    )
    profiles = snapshot["profiles"] if available else {}
    row = profiles.get(key, {})
    loss = _cross_symbol_loss(row)
    previous_loss = {}
    other_family_loss = {}
    artifact = _REGISTRY_VERSION.fullmatch(version) if available else None
    if artifact and row.get("sample_count", 0) < MIN_LIFECYCLES:
        # An artifact refresh does not establish a new track record. Keep the
        # previous loss signal until it ages out or the new cohort has evidence.
        # The comparison stays inside the same risk budget: a loss produced
        # under a different budget is no evidence about entries sized by
        # this one.
        previous_key = _latest_established_profile(
            profiles,
            side=side,
            horizon=horizon,
            family=family,
            risk_tier=risk_tier,
            before=artifact["created"],
        )
        if previous_key and _cross_symbol_loss(profiles[previous_key]):
            previous_loss = {
                "previous_losing_cohort": {"cohort": previous_key, **profiles[previous_key]},
            }
        else:
            # A different model can propose the same exposure in the same
            # market. Keep its track record separate from the shared guard.
            other_family = "local_ai_tools" if family == "local_ml" else "local_ml"
            other_key = _latest_established_profile(
                profiles,
                side=side,
                horizon=horizon,
                family=other_family,
                risk_tier=risk_tier,
            )
            if other_key and _cross_symbol_loss(profiles[other_key]):
                other_family_loss = {
                    "other_family_losing_cohort": {
                        "cohort": other_key,
                        "family": other_family,
                        **profiles[other_key],
                    },
                }
    return {
        "cohort": key,
        "available": available,
        **row,
        **previous_loss,
        **other_family_loss,
        "blocked": not available or loss or bool(previous_loss) or bool(other_family_loss),
        "reason": "training_settlements_unavailable"
        if not available
        else "cross_symbol_training_loss"
        if loss
        else "previous_version_cross_symbol_training_loss"
        if previous_loss
        else "other_model_family_cross_symbol_training_loss"
        if other_family_loss
        else "no_cross_symbol_training_loss",
    }


def _settled_model_versions(families, versions, local_version, profit_version, timeseries_version):
    """Use frozen selection lineage, with a bounded fallback for older single-family entries."""
    if not isinstance(families, list):
        return {}
    if isinstance(versions, dict):
        return {
            family: version
            for family, version in versions.items()
            if family in families and _key(version, "long", 1, family) is not None
        }
    if families == ["local_ml"]:
        return {"local_ml": local_version}
    if families == ["local_ai_tools"] and profit_version and profit_version == timeseries_version:
        return {"local_ai_tools": profit_version}
    return {}


def _settlement_utc(value: datetime | None) -> datetime | None:
    # SQLite returns naive UTC timestamps; PostgreSQL preserves the offset.
    if value is None:
        return None
    return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)


async def load_paper_training_profiles():
    from sqlalchemy import func, select

    from db.session import get_read_session_ctx
    from models.decision import AIDecision as D
    from models.trade import OkxPositionHistory as H
    from models.trade import Order
    from services.okx_order_fact_sync import is_confirmed_terminal_partial_order

    now = datetime.now(UTC)
    async with get_read_session_ctx(
        statement_timeout_ms=4000,
        transaction_isolation="REPEATABLE READ READ ONLY",
    ) as session:
        histories = (
            await session.execute(
                select(
                    H.id,
                    H.symbol,
                    H.side,
                    H.updated_at_okx.label("closed"),
                    H.opened_at.label("opened"),
                    H.realized_pnl.label("pnl"),
                    H.entry_order_ids,
                    H.pnl.label("gross"),
                    H.fee,
                    H.funding_fee,
                    H.raw_row["liqPenalty"].as_string().label("penalty"),
                )
                .where(
                    H.mode == "paper",
                    H.sync_status == "synced",
                    H.close_status == "full",
                    H.updated_at_okx > now - WINDOW,
                    H.updated_at_okx <= now,
                    # See CROSS_SYMBOL_WINDOW_START: the exit policy is fixed
                    # when a position is opened.  Positions opened before the
                    # current take-profit target closed under a former one and
                    # are not evidence about the current policy, even when they
                    # closed inside this window.  A missing open time keeps
                    # only the close-time bound (old rows stay conservative).
                    or_(
                        H.opened_at >= CROSS_SYMBOL_WINDOW_START,
                        and_(H.opened_at.is_(None), H.updated_at_okx >= CROSS_SYMBOL_WINDOW_START),
                    ),
                )
                .limit(ROW_LIMIT + 1)
            )
        ).all()
        if len(histories) > ROW_LIMIT:
            return {"status": "incomplete"}
        single = {
            h.id: str(h.entry_order_ids[0])
            for h in histories
            if isinstance(h.entry_order_ids, list) and len(h.entry_order_ids) == 1
        }
        if not single:
            return build_training_profiles([], now=now)
        snapshot = D.decision_learning_snapshot
        raw = D.raw_llm_response
        contract = snapshot["normal_paper_trade"]

        def recorded_tool_version(route):
            return func.coalesce(
                snapshot["local_ai_tools"][route]["model_version"].as_string(),
                raw["local_ai_tools"][route]["model_version"].as_string(),
            )

        entries = (
            await session.execute(
                select(
                    Order.exchange_order_id,
                    D.symbol,
                    D.action,
                    contract["prediction_horizon_minutes"],
                    snapshot["ml_signal"]["model_version"].as_string(),
                    contract["quant_evidence_families"],
                    contract["recent_side_loss_guard"]["training_model_versions"],
                    recorded_tool_version("profit_prediction"),
                    recorded_tool_version("time_series_prediction"),
                    contract["single_trade_risk_fraction_cap"],
                    Order.symbol,
                    Order.side,
                    Order.status,
                    Order.okx_state,
                    Order.okx_sync_status,
                    Order.okx_fill_contracts,
                    Order.okx_trade_ids,
                )
                .join_from(Order, D, D.id == Order.decision_id)
                .where(
                    Order.execution_mode == "paper",
                    D.is_paper.is_(True),
                    Order.status.in_(("filled", "partial", "partially_filled")),
                    Order.exchange_order_id.in_(set(single.values())),
                    contract["selection_reason"].as_string() == "paper_training_entry",
                    contract["authorized"].as_boolean().is_(True),
                )
            )
        ).all()
    by_order = defaultdict(list)
    for entry in entries:
        if not str(entry.exchange_order_id or "").strip():
            continue
        if entry.status == "filled" or is_confirmed_terminal_partial_order(entry):
            by_order[entry.exchange_order_id].append(entry)
    rows = []
    for h in histories:
        candidates = by_order.get(single.get(h.id), [])
        if len(candidates) != 1:
            continue
        (
            _,
            symbol,
            side,
            horizon,
            local_version,
            families,
            versions,
            profit_version,
            timeseries_version,
            risk_fraction_cap,
            order_symbol,
            order_side,
            *_fill_evidence,
        ) = candidates[0]
        if (
            symbol != h.symbol
            or side != h.side
            or order_symbol != h.symbol
            or {"long": "buy", "short": "sell"}.get(side) != order_side
        ):
            continue
        try:
            penalty = float(h.penalty or 0)
        except (TypeError, ValueError):
            continue
        if not isclose(
            h.gross + h.fee + h.funding_fee + penalty, h.pnl, rel_tol=1e-5, abs_tol=1e-6
        ):
            continue
        # A combined trade cannot establish which model family drove its PnL.
        if not isinstance(families, list) or len(families) != 1:
            continue
        for family, version in _settled_model_versions(
            families,
            versions,
            local_version,
            profit_version,
            timeseries_version,
        ).items():
            rows.append(
                dict(
                    id=h.id,
                    symbol=symbol,
                    side=side,
                    closed=_settlement_utc(h.closed),
                    opened=_settlement_utc(h.opened),
                    pnl=h.pnl,
                    horizon=horizon,
                    version=version,
                    family=family,
                    risk_fraction_cap=risk_fraction_cap,
                )
            )
    return build_training_profiles(rows, now=now)
