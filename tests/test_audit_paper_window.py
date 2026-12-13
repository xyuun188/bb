"""Window audit tests use only isolated, in-memory exchange fixtures."""

from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from scripts.audit_paper_window import D, H, O, audit
from services.okx_order_fact_sync import OKX_SYNC_CONFIRMED

START = datetime.fromisoformat("2026-12-13T02:43:37+08:00")
T = START.astimezone(UTC)
SEC = timedelta(seconds=1)
END = T + timedelta(hours=1)


def test_cli_bootstraps_runtime_before_database_import(monkeypatch):
    import builtins
    import runpy
    import sys
    from pathlib import Path

    from scripts import runtime_env_bootstrap as boot

    root = Path(__file__).resolve().parents[1]
    events = []
    original_import = builtins.__import__

    def observe_import(name, *args, **kwargs):
        if name == "db.session":
            events.append(("db", None))
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(
        boot,
        "load_runtime_env_files",
        lambda *, project_root: events.append(("load", project_root)),
    )
    monkeypatch.setattr(
        boot,
        "drop_privileges_to_runtime_user_if_needed",
        lambda *, project_root: events.append(("drop", project_root)),
    )
    monkeypatch.setattr(sys, "argv", ["audit_paper_window", "--help"])
    monkeypatch.setattr(builtins, "__import__", observe_import)
    path = str(root / "scripts" / "audit_paper_window.py")
    runpy.run_path(path, run_name="audit_library")
    assert events == [("db", None)]
    events.clear()
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(path, run_name="__main__")
    assert exc.value.code == 0
    assert events == [("load", root), ("drop", root), ("db", None)]


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            for model in (D, H, O):
                await conn.run_sync(model.__table__.create)
        async with AsyncSession(engine) as db:
            yield db
    finally:
        await engine.dispose()


def decision(i, at, action="short", **kwargs):
    return D(
        id=i,
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=action,
        confidence=0.8,
        created_at=at,
        analysis_type="market",
        **kwargs,
    )


def order(i, at, key, side="sell", sync=OKX_SYNC_CONFIRMED):
    return O(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        decision_id=i,
        execution_mode="paper",
        side=side,
        status="filled",
        exchange_order_id=key,
        quantity=1,
        order_type="market",
        filled_at=at,
        created_at=at,
        okx_sync_status=sync,
    )


def close(key, opened, at, net, **kwargs):
    return H(
        row_identity=key,
        mode="paper",
        inst_id="BTC-USDT-SWAP",
        symbol="BTC/USDT",
        side="short",
        opened_at=opened,
        updated_at_okx=at,
        entry_order_ids=[key],
        pnl=net + 0.2,
        fee=-0.3,
        funding_fee=0.1,
        realized_pnl=net,
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("check", ["audit", "training"])
@pytest.mark.parametrize("partial_status", ["partial", "partially_filled"])
async def test_terminal_partial_entry_counts_only_with_exchange_evidence(
    session, monkeypatch, check, partial_status
):
    from contextlib import asynccontextmanager

    from db import session as db_session
    from services import paper_training_settlements as training
    from services.okx_order_fact_sync import OKX_SYNC_ORDER_DETAIL_CONFIRMED

    class Clock:
        @staticmethod
        def now(tz):
            return END.astimezone(tz)

    @asynccontextmanager
    async def read_session(**kwargs):
        yield session

    monkeypatch.setattr(training, "datetime", Clock)
    monkeypatch.setattr(db_session, "get_read_session_ctx", read_session)
    snapshot = {
        "normal_paper_trade": {
            "selection_reason": "paper_training_entry",
            "authorized": True,
            "prediction_horizon_minutes": 30,
            "quant_evidence_families": ["local_ml"],
        },
        "ml_signal": {"model_version": "fixture"},
    }
    cases = [
        {"status": "filled"},
        {"status": "filled"},
        {"status": "filled"},
        {
            "status": partial_status,
            "okx_sync_status": (
                OKX_SYNC_CONFIRMED
                if partial_status == "partial"
                else OKX_SYNC_ORDER_DETAIL_CONFIRMED
            ),
        },
        {"okx_state": "partially_filled"},
        {"okx_trade_ids": None},
        {"okx_fill_contracts": 0},
        {"okx_sync_status": "pending"},
    ]
    for i, changes in enumerate(cases, 1):
        key = f"entry-{i}"
        signal = decision(i, T, raw_llm_response=snapshot)
        entry = order(i, T + i * SEC, key)
        entry.status = "partial"
        entry.okx_state = "canceled"
        entry.okx_trade_ids = str(i)
        entry.okx_fill_contracts = 1
        for field, value in changes.items():
            setattr(entry, field, value)
        closed = close(key, T + i * SEC, T + (20 + i) * SEC, -1 if i <= 4 else 10)
        if i >= 4:
            signal.symbol = entry.symbol = closed.symbol = "ETH/USDT"
            closed.inst_id = "ETH-USDT-SWAP"
        session.add_all([signal, entry, closed])
    await session.flush()
    await session.execute(text("PRAGMA query_only=ON"))
    if check == "audit":
        report = await audit(session, START, END)
        assert report["confirmed_entry_orders"] == 4
        assert [r["linked_decisions"] for r in report["settlements"]] == [
            [1],
            [2],
            [3],
            [4],
            [],
            [],
            [],
            [],
        ]
    else:
        profiles = await training.load_paper_training_profiles()
        (profile,) = profiles["profiles"].values()
        assert profile == {
            "sample_count": 4,
            "symbol_count": 2,
            "losing_symbols": 2,
            "net_usdt": -4,
        }
        assert training.training_feedback(profiles, version="fixture", side="short", horizon=30)[
            "blocked"
        ]


@pytest.mark.asyncio
async def test_cross_restart_orders_and_fee_after_accounting(session):
    session.add_all(
        [
            decision(1, T - SEC),
            decision(2, T),
            decision(3, T + SEC),
            decision(4, END),
            decision(5, T, is_paper=False),
            order(1, T, "old-signal"),
            order(2, T + SEC, "entry"),
            order(2, T + SEC, "entry"),
            order(2, T + 2 * SEC, "exit", "buy"),
            order(3, T + SEC, "not-confirmed", sync=None),
            order(4, END, "late"),
            close("prior", T - SEC, T, -3),
            close("entry", T + SEC, T + 2 * SEC, 1),
            close("partial", T, T + SEC, -100, close_status="partial"),
            close("pending", T, T + SEC, -100, sync_status="pending"),
            close("late", T, END, 50),
        ]
    )
    await session.flush()
    await session.execute(text("PRAGMA query_only=ON"))
    data = await audit(session, START, END)
    assert data["market_actions"] == {"short": 2}
    assert data["confirmed_entry_orders"] == 2
    assert data["entries"][0]["prior_decision"] is True
    assert data["projected_outcomes"] == {
        "confirmed_entry": 1,
        "order_without_confirmed_entry_in_window": 1,
    }
    assert data["excluded_filled_rows"] == {
        "duplicate_id": 1,
        "exit_or_unlinked": 1,
        "unconfirmed_or_missing_id": 1,
    }
    assert data["by_open_time"]["prior"]["net_usdt"] == -3
    assert data["by_open_time"]["new"]["net_usdt"] == 1
    assert data["settlements"][1]["linked_decisions"] == [2]
    totals = data["full_closes"]
    assert totals["records"] == 2 and totals["net_usdt"] == -2
    assert totals["signed_fees_usdt"] == -0.6 and totals["signed_funding_usdt"] == 0.2
    assert totals["other_or_unreconciled_usdt"] == 0
    assert totals["closed_trade_drawdown_usdt"] == 3
    assert totals["profit_factor"] == pytest.approx(1 / 3)


@pytest.mark.asyncio
async def test_training_capacity_and_policy_blockers_match_service(session):
    from ai_brain.base_model import Action, DecisionOutput
    from services.entry_capacity import PAPER_TRAINING_SAME_SIDE_LIMIT, EntryCapacityPolicy
    from services.entry_funnel_diagnostics import classify_entry_funnel_reason

    signal = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.SHORT,
        confidence=0.8,
        reasoning="capacity check",
        raw_response={"normal_paper_trade": {"selection_reason": "paper_training_entry"}},
    )
    positions = [
        {"symbol": f"ASSET{i}/USDT", "quantity": 1, "side": "short", "notional_usdt": 100}
        for i in range(PAPER_TRAINING_SAME_SIDE_LIMIT)
    ]
    capacity = EntryCapacityPolicy(str).paper_training_review_capacity(signal, positions)
    assert capacity["passed"] is False and capacity["total_passed"] is True
    cases = [
        ({"profit_risk_sizing": {"paper_training_review_capacity": capacity}}, "shadow_training"),
        ({"policy_blocker": "paper_training_pending_orders_unavailable"}, "shadow_training"),
        (
            {"opportunity_score": {"execution_final_blocker": capacity["block_reason"]}},
            "shadow_training",
        ),
        (
            {"profit_risk_sizing": {"paper_training_order_economics": {"passed": False}}},
            "profit_gate_blocked",
        ),
        ({}, "no_candidate"),
    ]
    for i, (raw, expected) in enumerate(cases, 1):
        assert (
            classify_entry_funnel_reason(
                raw=raw, action="hold", was_executed=False, has_order=False
            )
            == expected
        )
        session.add(decision(i, T + i * SEC, "hold", raw_llm_response=raw))
    await session.flush()
    report = await audit(session, START, END)
    assert report["projected_outcomes"] == {
        "shadow_training": 3,
        "profit_gate_blocked": 1,
        "no_candidate": 1,
    }
    assert report["confirmed_entry_orders"] is None


@pytest.mark.asyncio
async def test_guard_is_not_a_rejected_order_and_is_not_double_counted(session):
    block = "direction_support_recent_side_loss"
    for i in range(301):
        guard = {"side_blocked": i > 0, "side_sample_count": 30, "side_fee_after_pnl_usdt": -10}
        selection = {
            "by_side": {"short": {"recent_side_loss_guard": guard}},
            "blocking_reasons_by_side": {"short": [block, "other"] if not i else [block, block]},
        }
        session.add(
            decision(
                i + 1, T + i * SEC, "hold", raw_llm_response={"paper_trade_selection": selection}
            )
        )
    await session.flush()
    report = await audit(session, START, END)
    assert report["market_actions"] == {"hold": 301}
    assert sum(report["projected_outcomes"].values()) == 301
    assert report["first_observed_side_pause"]["short"] == {
        "utc": T + SEC,
        "samples": 30,
        "net_usdt": -10,
    }
    assert report["direction_diagnostics_nonexclusive"]["short"] == {
        "guard_observed": 301,
        "whole_side_paused": 300,
        "loss_guard_listed": 301,
        "loss_guard_only": 300,
    }
    assert report["confirmed_entry_orders"] is None


@pytest.mark.asyncio
async def test_no_rows_is_not_zero_pnl(session):
    data = await audit(session, START, END)
    assert data["evidence"] == "no_window_evidence"
    assert data["full_closes"]["net_usdt"] is None
    assert data["confirmed_entry_orders"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start,end", [(T, T), (T, T + timedelta(days=3)), (T.replace(tzinfo=None), END)]
)
async def test_invalid_windows_are_rejected_before_read(start, end):
    with pytest.raises(ValueError):
        await audit(None, start, end)
