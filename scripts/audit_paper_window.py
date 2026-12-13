"""Read-only paper audit. Times are ISO 8601 with offsets; end is exclusive.

Run from the project root: python -m scripts.audit_paper_window --start
2026-12-13T00:00:00+08:00 --restart 2026-12-13T02:43:37+08:00 --end
2026-12-13T14:14:32+08:00. Reports current reconciled facts by event time,
not a reconstruction of when each exchange fact first became known.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from math import fsum
from pathlib import Path

from sqlalchemy import select

if __name__ == "__main__":
    # db.session imports settings, so bootstrap before importing application modules.
    from scripts.runtime_env_bootstrap import (
        drop_privileges_to_runtime_user_if_needed,
        load_runtime_env_files,
    )

    root = Path(__file__).resolve().parents[1]
    load_runtime_env_files(project_root=root)
    drop_privileges_to_runtime_user_if_needed(project_root=root)

from db.session import close_db, get_read_session_ctx  # noqa: E402
from models.decision import AIDecision as D  # noqa: E402
from models.trade import OkxPositionHistory as H  # noqa: E402
from models.trade import Order as O  # noqa: E402
from services.entry_funnel_diagnostics import classify_entry_funnel_reason  # noqa: E402
from services.okx_order_fact_sync import is_confirmed_terminal_partial_order  # noqa: E402
from services.trade_fact_trust import TRUSTED_OKX_ORDER_SYNC_STATUSES  # noqa: E402

SIDES = {"long": "buy", "short": "sell"}


def _utc(value):
    return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)


def _obj(value):
    return value if isinstance(value, dict) else {}


def _summary(rows):
    if not rows:
        return {"records": 0, "net_usdt": None}
    pnl = [row.realized_pnl for row in rows]
    gains = fsum(n for n in pnl if n > 0)
    losses = -fsum(n for n in pnl if n < 0)
    peak = equity = drawdown = 0.0
    for n in pnl:
        equity += n
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    return {
        "records": len(rows),
        "wins": sum(n > 0 for n in pnl),
        "losses": sum(n < 0 for n in pnl),
        "net_usdt": round(fsum(pnl), 8),
        "gross_usdt": round(fsum(r.pnl for r in rows), 8),
        "signed_fees_usdt": round(fsum(r.fee for r in rows), 8),
        "signed_funding_usdt": round(fsum(r.funding_fee for r in rows), 8),
        "other_or_unreconciled_usdt": round(
            fsum(r.realized_pnl - r.pnl - r.fee - r.funding_fee for r in rows), 8
        ),
        "profit_factor": round(gains / losses, 6) if losses else None,
        "closed_trade_drawdown_usdt": round(drawdown, 8),
    }


async def audit(session, start, end):
    if start.utcoffset() is None or end.utcoffset() is None:
        raise ValueError("explicit time zone required")
    start, end = _utc(start), _utc(end)
    if not timedelta(0) < end - start <= timedelta(days=2):
        raise ValueError("expected a positive window of at most 48 hours")

    market = (D.is_paper.is_(True), D.analysis_type == "market")
    orders = (
        await session.execute(
            select(
                O.exchange_order_id,
                O.decision_id,
                O.symbol,
                O.side,
                O.status,
                O.okx_state,
                O.okx_fill_contracts,
                O.okx_trade_ids,
                O.okx_sync_status,
                O.filled_at,
                D.action,
                D.symbol.label("decision_symbol"),
                D.created_at,
            )
            .outerjoin(D, (D.id == O.decision_id) & market[0] & market[1])
            .where(
                O.execution_mode == "paper",
                O.status.in_(("filled", "partial", "partially_filled")),
                O.filled_at >= start,
                O.filled_at < end,
            )
            .order_by(O.filled_at, O.id)
        )
    ).all()
    entries = {}
    excluded = Counter()
    for order in orders:
        key = str(order.exchange_order_id or "").strip()
        if (
            order.action not in SIDES
            or SIDES[order.action] != order.side
            or order.symbol != order.decision_symbol
        ):
            excluded["exit_or_unlinked"] += 1
        elif not key or not (
            (order.status == "filled" and order.okx_sync_status in TRUSTED_OKX_ORDER_SYNC_STATUSES)
            or is_confirmed_terminal_partial_order(order)
        ):
            excluded["unconfirmed_or_missing_id"] += 1
        elif key in entries:
            excluded["duplicate_id"] += 1
        else:
            entries[key] = order
    filled = {order.decision_id for order in entries.values()}
    raw = D.raw_llm_response
    selection = raw["paper_trade_selection"]
    has_order = (
        select(O.id)
        .where(O.execution_mode == "paper", O.decision_id == D.id, O.created_at < end)
        .exists()
    )
    query = (
        select(
            D.id,
            D.created_at,
            D.action,
            D.execution_reason,
            has_order.label("has_order"),
            selection["selected"].label("selected"),
            selection["diagnostic_status"].label("diagnostic_status"),
            selection["selection_reason"].label("selection_reason"),
            selection["blocking_reasons_by_side"].label("reasons"),
            *(selection["by_side"][side]["recent_side_loss_guard"].label(side) for side in SIDES),
            raw["market_entry_instrument_recheck"].label("instrument"),
            raw["policy_blocker"].label("policy_blocker"),
            raw["opportunity_score"]["execution_final_blocker"].label("execution_final_blocker"),
            raw["profit_risk_sizing"]["paper_training_review_capacity"].label("capacity"),
            raw["profit_risk_sizing"]["paper_training_order_economics"].label("economics"),
            raw["normal_paper_trade"]["authorized"].label("authorized"),
            raw["decision_state_machine"]["summary"].label("state"),
        )
        .where(*market, D.created_at >= start, D.created_at < end)
        .order_by(D.created_at, D.id)
    )
    actions, outcomes = Counter(), Counter()
    guards = {side: Counter() for side in SIDES}
    first_pause = {}
    first = last = None
    result = await session.stream(query.execution_options(yield_per=128))
    try:
        async for row in result:
            first = first or _utc(row.created_at)
            last = _utc(row.created_at)
            actions[row.action or "unknown"] += 1
            for side in SIDES:
                guard = _obj(getattr(row, side))
                counts = guards[side]
                if guard:
                    counts["guard_observed"] += 1
                if guard.get("side_blocked") is True:
                    counts["whole_side_paused"] += 1
                    first_pause.setdefault(
                        side,
                        {
                            "utc": last,
                            "samples": guard.get("side_sample_count"),
                            "net_usdt": guard.get("side_fee_after_pnl_usdt"),
                        },
                    )
                reasons = _obj(row.reasons).get(side)
                if isinstance(reasons, list) and "direction_support_recent_side_loss" in reasons:
                    counts["loss_guard_listed"] += 1
                    if all(r == "direction_support_recent_side_loss" for r in reasons):
                        counts["loss_guard_only"] += 1
            if row.id in filled:
                outcomes["confirmed_entry"] += 1
            elif row.has_order:
                outcomes["order_without_confirmed_entry_in_window"] += 1
            else:
                reason = classify_entry_funnel_reason(
                    raw={
                        "paper_trade_selection": {
                            "selected": row.selected,
                            "selection_reason": row.selection_reason,
                            "diagnostic_status": row.diagnostic_status,
                        },
                        "normal_paper_trade": {"authorized": row.authorized},
                        "market_entry_instrument_recheck": row.instrument,
                        "policy_blocker": row.policy_blocker,
                        "opportunity_score": {
                            "execution_final_blocker": row.execution_final_blocker
                        },
                        "profit_risk_sizing": {
                            "paper_training_review_capacity": row.capacity,
                            "paper_training_order_economics": row.economics,
                        },
                        "decision_state_machine": {"summary": row.state},
                    },
                    action=row.action,
                    was_executed=False,
                    has_order=False,
                    reason=row.execution_reason,
                )
                outcomes[reason or "unknown"] += 1
    finally:
        await result.close()

    closes = (
        await session.execute(
            select(
                H.symbol,
                H.side,
                H.opened_at,
                H.updated_at_okx,
                H.pnl,
                H.fee,
                H.funding_fee,
                H.realized_pnl,
                H.entry_order_ids,
            )
            .where(
                H.mode == "paper",
                H.sync_status == "synced",
                H.close_status == "full",
                H.updated_at_okx >= start,
                H.updated_at_okx < end,
            )
            .order_by(H.updated_at_okx, H.id)
        )
    ).all()
    cohorts = {"prior": [], "new": [], "unknown": []}
    details = []
    for row in closes:
        opened = _utc(row.opened_at) if row.opened_at else None
        closed = _utc(row.updated_at_okx)
        cohort = (
            "unknown" if not opened or opened > closed else ("prior" if opened < start else "new")
        )
        cohorts[cohort].append(row)
        ids = row.entry_order_ids if isinstance(row.entry_order_ids, list) else []
        matches = [entries[str(i)] for i in ids if str(i) in entries]
        details.append(
            {
                "symbol": row.symbol,
                "side": row.side,
                "opened_utc": opened,
                "closed_utc": closed,
                "cohort": cohort,
                "net_usdt": row.realized_pnl,
                "gross_usdt": row.pnl,
                "fee": row.fee,
                "funding": row.funding_fee,
                "linked_decisions": [
                    o.decision_id
                    for o in matches
                    if o.symbol == row.symbol and o.action == row.side
                ],
            }
        )
    return {
        "start_utc": start,
        "end_exclusive_utc": end,
        "evidence": "observed_rows_only" if actions or orders or closes else "no_window_evidence",
        "first_decision_utc": first,
        "last_decision_utc": last,
        "market_actions": actions,
        "projected_outcomes": outcomes,
        "direction_diagnostics_nonexclusive": guards,
        "first_observed_side_pause": first_pause,
        "confirmed_entry_orders": len(entries) if orders else None,
        "excluded_filled_rows": excluded,
        "entries": [
            {
                "symbol": o.symbol,
                "side": o.action,
                "decision": o.decision_id,
                "filled_utc": _utc(o.filled_at),
                "prior_decision": _utc(o.created_at) < start,
            }
            for o in entries.values()
        ],
        "full_closes": _summary(closes),
        "by_open_time": {k: _summary(v) for k, v in cohorts.items()},
        "by_side": {s: _summary([r for r in closes if r.side == s]) for s in SIDES},
        "settlements": details,
    }


async def main(args):
    if args.restart and not args.start < args.restart < args.end:
        raise ValueError("restart must be strictly inside the reporting window")
    try:
        async with get_read_session_ctx(
            transaction_isolation="REPEATABLE READ READ ONLY", statement_timeout_ms=30000
        ) as session:
            reports = {"window": await audit(session, args.start, args.end)}
            if args.restart:
                reports["since_restart"] = await audit(session, args.restart, args.end)
        print(json.dumps(reports, ensure_ascii=False, default=str, allow_nan=False))
    finally:
        await close_db()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("start", "end", "restart"):
        parser.add_argument(f"--{name}", type=datetime.fromisoformat, required=name != "restart")
    asyncio.run(main(parser.parse_args()))
