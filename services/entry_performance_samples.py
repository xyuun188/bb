"""Closed trade samples for the direction and instrument loss guards."""

from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from math import fsum
from typing import Any

from services.trade_fact_trust import closed_position_trade_fact_trusted, split_exchange_order_ids


async def guard_settlements(
    repository: Any,
    *,
    execution_mode: str,
    model_name: str,
    limit: int,
    include_open: bool = False,
):
    """Use proven paper entry ownership for model-scoped performance guards."""
    load = getattr(repository, "paper_guard_settlements", None)
    if execution_mode == "paper" and model_name and callable(load):
        return await load(
            model_name=model_name,
            limit=limit,
            include_open=include_open,
        )
    return await repository.get_position_records(
        execution_mode=execution_mode,
        model_name=model_name,
        is_open=None if include_open else False,
        limit=limit,
    )


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)


def entry_returns(
    rows: Iterable[Any],
    *,
    window_start: datetime,
    window_end: datetime,
    policy_start: datetime | None = None,
) -> Iterator[tuple[str, str, float, datetime]]:
    """Net trusted in-window paper exits per entry before computing wins or losses.

    OKX can reuse a position ID across entries, and a residual can have a new
    creation time. Only an identical nonempty set of entry orders links legs.
    """
    grouped: dict[tuple[str, str, str, frozenset[str]], list[tuple[float, datetime]]] = {}
    for row in rows:
        closed = _utc(getattr(row, "closed_at", None))
        if (
            closed is None
            or not window_start <= closed <= window_end
            or getattr(row, "is_open", False)
        ):
            continue
        if not closed_position_trade_fact_trusted(row):
            continue
        opened = _utc(getattr(row, "created_at", None))
        if policy_start is not None and opened is not None and opened < policy_start:
            continue
        symbol = str(getattr(row, "symbol", "") or "")
        side = "short" if str(getattr(row, "side", "")).lower() == "short" else "long"
        pnl = float(getattr(row, "realized_pnl", 0.0) or 0.0)
        if getattr(row, "execution_mode", None) == "paper" and symbol:
            orders = frozenset(
                split_exchange_order_ids(getattr(row, "entry_exchange_order_id", None))
            )
            if orders:
                key = (symbol, side, str(getattr(row, "model_name", "")), orders)
                grouped.setdefault(key, []).append((pnl, closed))
                continue
        yield symbol, side, pnl, closed

    for (symbol, side, _, _orders), legs in grouped.items():
        yield symbol, side, fsum(pnl for pnl, _ in legs), max(t for _, t in legs)
