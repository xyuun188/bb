from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Any

from ai_brain.base_model import Action, DecisionOutput
from services.dynamic_exit_policy import MIN_RESIDUAL_POSITION_NOTIONAL_USDT
from services.entry_direction_support import (
    GLOBAL_SIDE_LOSS_MAX_PROFIT_FACTOR,
    GLOBAL_SIDE_LOSS_MIN_SAMPLES,
)
from services.normal_paper_trade import PAPER_TRAINING_REVIEW_GROUP_LIMIT

NormalizeSymbol = Callable[[Any], str | None]
StagedEntryCounts = dict[str, dict[Any, int]]


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) else None


def _positive_number(value: Any, *, absolute: bool = False) -> float | None:
    number = _finite_number(value)
    if number is None:
        return None
    if absolute:
        number = abs(number)
    return number if number > 0.0 else None


def _position_notional_usdt(position: dict[str, Any]) -> float | None:
    """Current notional of one open position, or None when it cannot be valued."""

    reported = _positive_number(
        position.get("notional_usdt")
        or position.get("notional_usd")
        or position.get("position_value_usdt"),
    )
    if reported is not None:
        return reported
    quantity = _positive_number(position.get("quantity"), absolute=True)
    price = _positive_number(
        position.get("current_price") or position.get("markPrice") or position.get("lastPrice"),
    )
    return quantity * price if quantity is not None and price is not None else None


def _position_side(position: dict[str, Any]) -> str:
    info = position.get("info")
    info = info if isinstance(info, dict) else {}
    side = str(position.get("side") or info.get("posSide") or "").lower()
    if side in {"long", "buy"}:
        return "long"
    if side in {"short", "sell"}:
        return "short"
    return ""


# Training positions on one side share the same market event risk: a single
# adverse move stops all of them at once.  With twelve slots all filled by
# shorts, one rally produced thirteen simultaneous stop-outs.
PAPER_TRAINING_SAME_SIDE_LIMIT = 8
PAPER_TRAINING_REVIEW_CAPACITY_FULL = "paper_training_review_capacity_full"
PAPER_TRAINING_SAME_SIDE_CAPACITY_FULL = "paper_training_same_side_capacity_full"


@dataclass(frozen=True, slots=True)
class EntryCapacityPolicy:
    """Prevent duplicate symbol exposure while tracking current-round reservations."""

    normalize_symbol: NormalizeSymbol

    def empty_staged_counts(self) -> StagedEntryCounts:
        """Return the per-round staged-entry counters used before orders are submitted."""

        return {"model_totals": {}, "symbol_side": {}, "side_totals": {}}

    def paper_training_review_groups(
        self,
        open_positions: list[dict[str, Any]],
    ) -> set[tuple[str, str]]:
        """Count only positions that are large enough to be worth a review slot.

        A residual position below the exit policy's minimum residual notional
        cannot be sliced further and is closed as a whole the next time it is
        eligible.  Until then it must not consume one of the bounded training
        review slots, otherwise leftover fragments block every new entry as
        "capacity full".  A position whose size cannot be valued still counts.
        """

        return {
            (str(position.get("model_name") or "ensemble_trader"), symbol)
            for position in self._review_capacity_positions(open_positions)
            if (symbol := self.normalize_symbol(position.get("symbol")))
        }

    def _review_capacity_positions(
        self,
        open_positions: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return [
            position
            for position in open_positions
            if isinstance(position, dict)
            and self._is_effective_open_position(position)
            and self.normalize_symbol(position.get("symbol"))
            and self._counts_toward_review_capacity(position)
        ]

    @staticmethod
    def _counts_toward_review_capacity(position: dict[str, Any]) -> bool:
        notional = _position_notional_usdt(position)
        return notional is None or notional >= MIN_RESIDUAL_POSITION_NOTIONAL_USDT

    def paper_training_review_capacity(
        self,
        decision: DecisionOutput,
        open_positions: list[dict[str, Any]],
        *,
        pending_orders: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        raw = decision.raw_response
        trade = raw.get("normal_paper_trade") if isinstance(raw, dict) else None
        if not decision.is_entry or not isinstance(trade, dict):
            return None
        if trade.get("selection_reason") != "paper_training_entry":
            return None
        capacity_positions = self._review_capacity_positions(open_positions)
        open_groups = self.paper_training_review_groups(open_positions)
        open_symbols = {symbol for _, symbol in open_groups}
        pending_orders = pending_orders or []
        pending_symbols = {
            symbol for order in pending_orders if (symbol := self._pending_entry_symbol(order))
        }
        pending_groups = pending_symbols - open_symbols
        count = len(open_groups) + len(pending_groups)
        decision_side = "long" if decision.action == Action.LONG else "short"
        side_loss_guard = trade.get("recent_side_loss_guard")
        side_loss_guard = side_loss_guard if isinstance(side_loss_guard, dict) else {}
        side_sample_count = side_loss_guard.get("side_sample_count")
        side_profit_factor = _finite_number(side_loss_guard.get("side_profit_factor"))
        side_fee_after_pnl = side_loss_guard.get("side_fee_after_pnl_usdt")
        try:
            side_sample_count = max(int(side_sample_count), 0)
        except (TypeError, ValueError, OverflowError):
            side_sample_count = 0
        try:
            side_fee_after_pnl = float(side_fee_after_pnl)
        except (TypeError, ValueError, OverflowError):
            side_fee_after_pnl = None
        loss_evidence_trusted = bool(
            side_loss_guard.get("side_enabled") is True
            and side_loss_guard.get("side_evidence_complete") is True
            and side_loss_guard.get("side_minimum_samples") == GLOBAL_SIDE_LOSS_MIN_SAMPLES
            and side_loss_guard.get("side_maximum_profit_factor")
            == GLOBAL_SIDE_LOSS_MAX_PROFIT_FACTOR
            and side_fee_after_pnl is not None
            and isfinite(side_fee_after_pnl)
            and side_fee_after_pnl < 0.0
            and side_profit_factor is not None
            and side_profit_factor <= GLOBAL_SIDE_LOSS_MAX_PROFIT_FACTOR
        )
        same_side_limit = PAPER_TRAINING_SAME_SIDE_LIMIT
        if loss_evidence_trusted and side_sample_count >= GLOBAL_SIDE_LOSS_MIN_SAMPLES:
            same_side_limit = 0
        elif loss_evidence_trusted:
            same_side_limit = min(
                PAPER_TRAINING_SAME_SIDE_LIMIT,
                GLOBAL_SIDE_LOSS_MIN_SAMPLES - side_sample_count,
            )
        same_side_count = sum(
            1 for position in capacity_positions if _position_side(position) == decision_side
        ) + sum(
            1
            for order in pending_orders
            if self._pending_entry_side(order) == decision_side
            and self._pending_entry_symbol(order) not in open_symbols
        )
        total_passed = count < PAPER_TRAINING_REVIEW_GROUP_LIMIT
        same_side_passed = same_side_count < same_side_limit
        return {
            "open_review_groups": len(open_groups),
            "pending_entry_review_groups": len(pending_groups),
            "same_symbol_pending_entry": self.normalize_symbol(decision.symbol) in pending_symbols,
            "training_review_group_limit": PAPER_TRAINING_REVIEW_GROUP_LIMIT,
            "same_side_open_review_groups": same_side_count,
            "training_same_side_limit": same_side_limit,
            "side_loss_guard_limited": loss_evidence_trusted,
            "side_loss_sample_count": side_sample_count,
            "side_loss_fee_after_pnl_usdt": side_fee_after_pnl,
            "side_loss_profit_factor": side_profit_factor,
            "total_passed": total_passed,
            "same_side_passed": same_side_passed,
            "passed": total_passed and same_side_passed,
            "block_reason": (
                PAPER_TRAINING_REVIEW_CAPACITY_FULL
                if not total_passed
                else PAPER_TRAINING_SAME_SIDE_CAPACITY_FULL
                if not same_side_passed
                else None
            ),
        }

    def _pending_entry_side(self, order: dict[str, Any]) -> str:
        if self._pending_entry_symbol(order) is None:
            return ""
        info = order.get("info")
        info = info if isinstance(info, dict) else {}
        position_side = str(info.get("posSide") or "").lower()
        if position_side in {"long", "short"}:
            return position_side
        side = str(order.get("side") or info.get("side") or "").lower()
        return "long" if side == "buy" else "short" if side == "sell" else ""

    def _pending_entry_symbol(self, order: dict[str, Any]) -> str | None:
        info = order.get("info")
        info = info if isinstance(info, dict) else {}
        reduce_only = order.get("reduceOnly")
        if reduce_only in (None, ""):
            reduce_only = info.get("reduceOnly")
        side = str(order.get("side") or info.get("side") or "").lower()
        position_side = str(info.get("posSide") or "").lower()
        if str(reduce_only or "").lower() in {"true", "1"} or (side, position_side) in {
            ("sell", "long"),
            ("buy", "short"),
        }:
            return None
        return self.normalize_symbol(order.get("symbol") or info.get("instId"))

    def reason(
        self,
        model_name: str,
        decision: DecisionOutput,
        open_positions: list[dict],
        staged_entry_counts: StagedEntryCounts,
    ) -> str | None:
        if not decision.is_entry:
            return None
        symbol = self.normalize_symbol(decision.symbol)
        if not symbol:
            return "交易对无法规范化，系统未创建新的模拟盘仓位。"
        for position in open_positions or []:
            if not isinstance(position, dict) or not self._is_effective_open_position(position):
                continue
            if self.normalize_symbol(position.get("symbol")) == symbol:
                return (
                    f"{symbol} 已有未平仓仓位；新观点保留为分析记录，"
                    "由持仓管理链处理现有仓位，不重复或反向开仓。"
                )
        staged_symbol_side = self._stage_dict(staged_entry_counts, "symbol_side")
        if any(key[1] == symbol and count > 0 for key, count in staged_symbol_side.items()):
            return f"{symbol} 本轮已有待提交开仓，系统不重复提交。"
        del model_name
        return None

    @staticmethod
    def _is_effective_open_position(position: dict[str, Any]) -> bool:
        if position.get("is_open", True) is False:
            return False
        if "quantity" not in position:
            return True
        try:
            return float(position.get("quantity") or 0.0) > 1e-12
        except (TypeError, ValueError):
            return True

    @staticmethod
    def _stage_dict(staged_entry_counts: StagedEntryCounts, key: str) -> dict[Any, int]:
        value = staged_entry_counts.get(key)
        if isinstance(value, dict):
            return value
        value = {}
        staged_entry_counts[key] = value
        return value

    def reserve_slot(
        self,
        model_name: str,
        decision: DecisionOutput,
        staged_entry_counts: StagedEntryCounts,
    ) -> None:
        """Reserve capacity for an entry selected earlier in the current round."""

        if not decision.is_entry:
            return

        staged_model_totals = self._stage_dict(staged_entry_counts, "model_totals")
        staged_symbol_side = self._stage_dict(staged_entry_counts, "symbol_side")
        staged_side_totals = self._stage_dict(staged_entry_counts, "side_totals")

        side = "long" if decision.action == Action.LONG else "short"
        staged_side_totals[side] = int(staged_side_totals.get(side, 0)) + 1
        staged_key = (model_name, self.normalize_symbol(decision.symbol), side)
        if staged_key not in staged_symbol_side:
            staged_model_totals[model_name] = int(staged_model_totals.get(model_name, 0)) + 1
        staged_symbol_side[staged_key] = int(staged_symbol_side.get(staged_key, 0)) + 1

    def release_slot(
        self,
        model_name: str,
        decision: DecisionOutput,
        staged_entry_counts: StagedEntryCounts,
    ) -> None:
        """Release a staged entry when it did not become a real or pending order."""

        if not decision.is_entry:
            return

        staged_model_totals = self._stage_dict(staged_entry_counts, "model_totals")
        staged_symbol_side = self._stage_dict(staged_entry_counts, "symbol_side")
        staged_side_totals = self._stage_dict(staged_entry_counts, "side_totals")
        side = "long" if decision.action == Action.LONG else "short"
        staged_key = (model_name, self.normalize_symbol(decision.symbol), side)
        symbol_side_count = int(staged_symbol_side.get(staged_key, 0))
        if symbol_side_count <= 0:
            return

        if symbol_side_count <= 1:
            staged_symbol_side.pop(staged_key, None)
            model_total = int(staged_model_totals.get(model_name, 0)) - 1
            if model_total > 0:
                staged_model_totals[model_name] = model_total
            else:
                staged_model_totals.pop(model_name, None)
        else:
            staged_symbol_side[staged_key] = symbol_side_count - 1

        side_total = int(staged_side_totals.get(side, 0)) - 1
        if side_total > 0:
            staged_side_totals[side] = side_total
        else:
            staged_side_totals.pop(side, None)
