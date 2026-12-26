"""Regressions for observed paper training and audit failures."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from config.settings import settings
from core.training_contracts import SHADOW_LABEL_VERSION
from db.session import close_db, get_session_ctx, init_db
from models.learning import ShadowBacktest
from scripts import train_local_ai_tools_models as trainer
from services import sync_service
from web_dashboard.api import system_audit


def test_training_count_query_covers_existing_crypto_index_predicate(monkeypatch):
    from services.ml_training_dataset import shadow_training_candidate_filters

    epoch = datetime(2026, 12, 1, tzinfo=UTC)
    query = select(ShadowBacktest.id).where(
        *shadow_training_candidate_filters(epoch, executable_features_only=True),
        *trainer.crypto_shadow_candidate_filters(),
    )
    sql = str(query.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
    assert SHADOW_LABEL_VERSION in sql
    assert "historical_market_path_only" in sql
    assert "inst_category" in sql
    assert "horizon_minutes IN (5, 15, 60, 240)" in sql


@pytest.mark.asyncio
async def test_training_count_excludes_old_historical_and_noncrypto_rows(tmp_path, monkeypatch):
    epoch = datetime(2026, 12, 1, tzinfo=UTC)
    await close_db()
    monkeypatch.setattr(
        settings, "database_url", f"sqlite+aiosqlite:///{(tmp_path / 'counts.db').as_posix()}"
    )
    monkeypatch.setattr(trainer, "load_training_data_start", lambda: epoch)
    await init_db()

    def sample(
        index,
        *,
        horizon=240,
        category="1",
        historical=False,
        label=SHADOW_LABEL_VERSION,
        status="completed",
        long_return=-0.2,
        minutes=1,
    ):
        created = epoch + timedelta(minutes=minutes)
        return ShadowBacktest(
            decision_id=index,
            model_name="test",
            execution_mode="paper",
            symbol="BTC/USDT",
            status=status,
            horizon_minutes=horizon,
            label_version=label,
            created_at=created,
            due_at=created + timedelta(minutes=horizon),
            long_return_pct=long_return,
            short_return_pct=0.2,
            feature_snapshot={
                "historical_market_path_only": historical,
                "market_fact": {"native_identity": {"contract_spec": {"inst_category": category}}},
            },
        )

    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    sample(1),
                    sample(2, long_return=0.3),
                    sample(3, horizon=15),
                    sample(4, historical=True),
                    sample(5, category="3"),
                    sample(6, label="old"),
                    sample(7, horizon=10),
                    sample(8, status="pending"),
                    sample(9, long_return=None),
                    sample(10, minutes=-1),
                ]
            )
            await session.commit()
        assert await trainer._completed_shadow_sample_count() == 3
    finally:
        await close_db()


@pytest.mark.parametrize(
    ("state", "sync", "fill_contracts", "trade_ids", "fee", "expected"),
    [
        ("canceled", "okx_confirmed", 76, "fill-1", 0.0078812, True),
        ("live", "okx_confirmed", 76, "fill-1", 0.0078812, False),
        ("canceled", "okx_unverified", 76, "fill-1", 0.0078812, False),
        ("canceled", "okx_confirmed", 0, "fill-1", 0.0078812, False),
        ("canceled", "okx_confirmed", 76, "", 0.0078812, False),
        ("canceled", "okx_confirmed", 76, "fill-1", None, False),
    ],
)
def test_partial_entry_fee_requires_confirmed_terminal_fill(
    state, sync, fill_contracts, trade_ids, fee, expected
):
    order = SimpleNamespace(
        exchange_order_id="entry-1",
        status="partial",
        okx_state=state,
        okx_sync_status=sync,
        okx_fill_contracts=fill_contracts,
        okx_trade_ids=trade_ids,
        okx_raw_fills={"fee_abs": fee, "fills_history_confirmed": True},
    )
    assert sync_service._authoritative_entry_fee_available(order) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("running", "fresh", "ready", "mode", "controlled", "expected_status", "message"),
    [
        (False, True, False, "paper", False, "critical", "报告已停止"),
        (False, True, True, "paper", False, "critical", "报告已停止"),
        (None, False, False, "paper", False, "critical", "状态不可用"),
        (True, False, False, "paper", False, "critical", "心跳已过期"),
        (False, True, False, "live", True, "warning", "intentionally stopped"),
    ],
)
async def test_trade_loop_reports_actual_runtime_state(
    monkeypatch,
    tmp_path,
    running,
    fresh,
    ready,
    mode,
    controlled,
    expected_status,
    message,
):
    await close_db()
    now = datetime.now(UTC)
    monkeypatch.setattr(
        settings, "database_url", f"sqlite+aiosqlite:///{(tmp_path / 'audit.db').as_posix()}"
    )
    monkeypatch.setattr(system_audit, "_now", lambda: now)
    monkeypatch.setattr(
        system_audit.mode_manager, "get_state", lambda: {"mode": mode, "paused": False}
    )
    runtime = {
        "mode": mode,
        "started_at": now - timedelta(hours=2),
        "decision_interval": 30,
        "heartbeat_at": now - timedelta(seconds=5 if fresh else 1200),
    }
    if running is not None:
        runtime["running"] = running
    monkeypatch.setattr(system_audit, "_load_trading_runtime_audit_window", lambda: runtime)
    monkeypatch.setattr(
        system_audit,
        "_phase3_dynamic_return_gate_status",
        lambda: {
            "ready": ready,
            "controlled_no_go": controlled,
        },
    )
    await init_db()
    try:
        card = await system_audit._trade_loop_audit()
        assert card["status"] == expected_status
        assert message in card["summary"]
        assert card["details"]["runtime_inactive"] is (running is False)
        assert card["details"]["runtime_unavailable"] is (running is None)
        if mode == "paper":
            assert system_audit._issue_ledger_from_cards([card])["summary"]["unresolved"] == 1
    finally:
        await close_db()


def test_runtime_window_preserves_missing_running_as_unknown(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(system_audit, "settings", SimpleNamespace(data_dir=tmp_path))
    (tmp_path / "trading_runtime_status.json").write_text(
        json.dumps({"started_at": "2026-12-26T06:00:00+00:00"}), encoding="utf-8"
    )
    assert system_audit._load_trading_runtime_audit_window().get("running") is None
