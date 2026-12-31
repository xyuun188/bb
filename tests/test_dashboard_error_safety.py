from __future__ import annotations

import sys
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx
import paramiko
import pytest

from config.settings import ENSEMBLE_TRADER_NAME, settings
from core.safe_output import safe_error_text
from core.server_monitor_probe import SERVER_MONITOR_REMOTE_COMMAND_TIMEOUT_SECONDS
from core.trading_mode import TradingMode
from db.session import close_db, get_session_ctx, init_db
from models.account import ExecutionEquitySnapshot
from models.decision import AIDecision
from models.trade import Order, Position
from services import server_monitor_status
from services.okx_order_fact_sync import OKX_SYNC_CONFIRMED
from services.okx_position_history_store import upsert_okx_position_history_row
from web_dashboard.api import dashboard, symbols


@pytest.mark.parametrize("selected", [True, False])
def test_paper_selection_display_preserves_side_blockers_without_mixing_them(
    selected: bool,
) -> None:
    blocker = "direction_support_expected_net_not_positive"
    selection = {
        "selected": selected,
        "selected_side": "short" if selected else "neutral",
        "blocking_reasons": [blocker],
        "by_side": {
            "short": {"eligible": True, "blocking_reasons": []},
            "long": {"eligible": False, "blocking_reasons": [blocker]},
        },
        "blocking_reasons_by_side": {"short": [], "long": [blocker]},
    }

    displayed = dashboard._display_paper_trade_selection(
        {
            "paper_trade_selection": selection,
        }
    )

    assert displayed["blocking_reasons"] == ([] if selected else [blocker])
    assert displayed["by_side"]["long"]["blocking_reasons"] == [blocker]
    assert displayed["blocking_reasons_by_side"]["long"] == [blocker]
    assert selection["blocking_reasons"] == [blocker]
    attribution = dashboard._build_decision_attribution(
        SimpleNamespace(action="short", was_executed=False),
        {
            "paper_trade_selection": selection,
            "entry_permission": {"granted": False, "blocking_reasons": ["real_blocker"]},
        },
        [],
    )
    assert attribution["paper_trade_selection"]["blocking_reasons"] == (
        [] if selected else [blocker]
    )
    assert attribution["entry_permission"]["blocking_reasons"] == ["real_blocker"]


def test_paper_selection_display_keeps_blockers_when_side_evidence_is_missing() -> None:
    selection = {
        "selected": True,
        "selected_side": "short",
        "blocking_reasons": ["unresolved_legacy_blocker"],
    }

    displayed = dashboard._display_paper_trade_selection(
        {
            "paper_trade_selection": selection,
        }
    )

    assert displayed["blocking_reasons"] == ["unresolved_legacy_blocker"]


def test_open_position_display_prefers_native_exchange_leverage() -> None:
    positions = dashboard._group_open_dashboard_positions(
        [
            {
                "id": 1,
                "model_name": ENSEMBLE_TRADER_NAME,
                "mode": "paper",
                "symbol": "XRP/USDT",
                "side": "long",
                "quantity": 581.0,
                "entry_price": 1.5248,
                "leverage": 1.0,
            }
        ],
        {
            ("XRP/USDT", "long"): {
                "quantity": 581.0,
                "entry_price": 1.5248,
                "mark_price": 1.5232,
                "upl": -0.92,
                "leverage": 23.0,
            }
        },
        mode="paper",
    )

    assert positions[0]["leverage"] == pytest.approx(23.0)


class _FixedDashboardDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        fixed = datetime(2026, 7, 27, 12, 0, tzinfo=UTC)
        return fixed.astimezone(tz) if tz is not None else fixed.replace(tzinfo=None)


def test_trade_reflection_authority_status_distinguishes_pending_and_linkage_failure() -> None:
    pending = dashboard._trade_reflection_authority_status(
        position=SimpleNamespace(
            settlement_status="settlement_exception",
            settlement_source="okx_position_history_settlement",
        ),
        reflection_source="okx_reconcile",
        authoritative_outcome=None,
    )
    missing_link = dashboard._trade_reflection_authority_status(
        position=SimpleNamespace(
            settlement_status="reconciled",
            settlement_source="okx_position_history_settlement",
        ),
        reflection_source="okx_reconcile",
        authoritative_outcome=None,
    )
    quarantined = dashboard._trade_reflection_authority_status(
        position=SimpleNamespace(
            settlement_status="settlement_quarantined",
            settlement_source="okx_position_history_identity_quarantine",
        ),
        reflection_source="okx_reconcile",
        authoritative_outcome=None,
    )
    orphan = dashboard._trade_reflection_authority_status(
        position=SimpleNamespace(
            settlement_status="settlement_quarantined",
            settlement_source="okx_position_history_identity_quarantine",
        ),
        reflection_source="okx_orphan_position_quarantine",
        authoritative_outcome=None,
    )

    assert pending["code"] == "authoritative_settlement_pending"
    assert pending["label"] == "等待权威结算"
    assert missing_link["code"] == "authoritative_outcome_linkage_missing"
    assert missing_link["label"] == "权威结果关联异常"
    assert quarantined["code"] == "authoritative_settlement_quarantined"
    assert quarantined["production_evidence_eligible"] is False
    assert quarantined["retryable"] is True
    lifecycle_quarantine = dashboard._trade_reflection_authority_status(
        position=SimpleNamespace(
            settlement_status="settlement_quarantined",
            settlement_source="okx_position_history_identity_quarantine",
            settlement_raw={"reason": "position_lifecycle_still_open"},
        ),
        reflection_source="okx_reconcile",
        authoritative_outcome=None,
    )
    assert lifecycle_quarantine["code"] == "authoritative_lifecycle_still_open"
    assert lifecycle_quarantine["retryable"] is True
    evidence_quarantine = dashboard._trade_reflection_authority_status(
        position=SimpleNamespace(
            settlement_status="settlement_quarantined",
            settlement_source="okx_position_history_identity_quarantine",
            settlement_raw={
                "reason": "position_lifecycle_still_open",
                "last_error_code": "lifecycle_fragment_allocation_incomplete",
                "quarantine_reason": "lifecycle_fragment_contract_conservation_unresolved",
            },
        ),
        reflection_source="okx_reconcile",
        authoritative_outcome=None,
    )
    assert evidence_quarantine["code"] == "authoritative_settlement_evidence_unresolved"
    assert evidence_quarantine["retryable"] is True
    superseded = dashboard._trade_reflection_authority_status(
        position=SimpleNamespace(
            settlement_status="superseded_position_residual",
            settlement_source="okx_current_position_deduplication",
        ),
        reflection_source="okx_reconcile",
        authoritative_outcome=None,
    )
    assert superseded["code"] == "authoritative_settlement_stopped"
    assert superseded["retryable"] is False
    assert orphan["code"] == "non_authoritative_local_position_quarantined"
    assert orphan["label"] == "本地孤立仓位已隔离"


def test_opening_funnel_legacy_unavailable_signal_is_observation_only() -> None:
    row = SimpleNamespace(
        symbol="GPS/USDT",
        was_executed=False,
        execution_reason="ExchangeAPIError: OKX API error [51001]",
    )

    assert dashboard._opening_funnel_is_analysis_only(row, {}, has_order=False) is True
    assert dashboard._opening_funnel_is_analysis_only(row, {}, has_order=True) is False


class _FakeServerInfo:
    host = "203.0.113.17"
    access_host = "203.0.113.17"
    port = 22
    username = "root"
    source_path = "model_server_info.txt"

    def redacted(self) -> dict[str, object]:
        return {
            "host": self.host,
            "access_host": self.access_host,
            "port": self.port,
            "username": self.username,
            "password": "***",
            "source_path": self.source_path,
        }


class _FakeSSH:
    def __init__(self) -> None:
        self.closed = False
        self.exec_calls: list[dict[str, Any]] = []

    def close(self) -> None:
        self.closed = True


def _confirmed_okx_order(
    *,
    symbol: str,
    exchange_order_id: str,
    side: str,
    quantity: float,
    price: float,
    filled_at: datetime,
    pnl: float = 0.0,
) -> Order:
    inst_id = symbol.replace("/", "-") + "-SWAP"
    return Order(
        model_name="okx_authoritative_sync",
        execution_mode="paper",
        symbol=symbol,
        side=side,
        order_type="market",
        quantity=quantity,
        price=price,
        status="filled",
        fee=0.0,
        exchange_order_id=exchange_order_id,
        filled_at=filled_at,
        created_at=filled_at,
        okx_inst_id=inst_id,
        okx_trade_ids=f"trade-{exchange_order_id}",
        okx_fill_contracts=quantity,
        okx_fill_pnl=pnl,
        okx_sync_status=OKX_SYNC_CONFIRMED,
        okx_raw_fills={
            "order_id": exchange_order_id,
            "trade_ids": [f"trade-{exchange_order_id}"],
            "inst_id": inst_id,
            "contracts": quantity,
            "contract_size": 1.0,
            "base_quantity": quantity,
            "avg_price": price,
            "fee_abs": 0.0,
            "fill_pnl": pnl,
            "timestamp": filled_at.isoformat(),
        },
    )


def _build_server_monitor_service(
    *,
    status: int = 0,
    stdout: str = "{}",
    stderr: str = "",
    raise_exc: Exception | None = None,
    clock=None,
) -> tuple[server_monitor_status.ServerMonitorStatusService, _FakeSSH]:
    ssh = _FakeSSH()

    def fake_exec_remote_command(*args: Any, **kwargs: Any) -> SimpleNamespace:
        ssh.exec_calls.append({"args": args, **kwargs})
        if raise_exc is not None:
            raise raise_exc
        return SimpleNamespace(status=status, stdout=stdout, stderr=stderr)

    service = server_monitor_status.ServerMonitorStatusService(
        model_id_provider=lambda: "qwen3-32b-trade",
        info_loader=lambda _root: _FakeServerInfo(),
        ssh_connector=lambda *args, **kwargs: ssh,
        command_executor=fake_exec_remote_command,
        clock=clock or server_monitor_status.monotonic,
    )
    return service, ssh


def test_safe_error_text_redacts_and_truncates_secret_bearing_text() -> None:
    leaked_value = "abcdefghijklmnopqrstuvwxyz123456"
    text = f"Authorization: Bearer {leaked_value} failed. x" * 120

    result = safe_error_text(text, limit=40)

    assert leaked_value not in result
    assert "Authorization: ***" in result
    assert len(result) == 43
    assert result.endswith("...")


def test_dashboard_execution_account_payload_separates_allocation_from_okx_equity(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        dashboard.settings,
        "execution_account_balances",
        {**dashboard.settings.execution_account_balances, "paper": 123.45},
    )
    monkeypatch.setattr(dashboard, "_trading_service", None)

    payload = dashboard._build_execution_account_status(
        "paper",
        paper_summary={"available_balance": 100.0, "positions": []},
        okx_account={"free": 200.0, "used": 10.0, "total": 250.0, "equity": 260.0},
        pnl_summary={},
    )

    assert payload["allocated_balance"] is None
    assert payload["account_balance_source_value"] == 260.0
    assert payload["account_equity"] == 260.0
    assert payload["okx_used_balance"] == pytest.approx(10.0)
    assert payload["open_positions"] == 0
    assert payload["used_margin"] == pytest.approx(0.0)
    assert payload["position_margin_used"] == pytest.approx(0.0)
    assert payload["paper_execution_used_margin"] == pytest.approx(0.0)


def test_dashboard_execution_account_uses_position_margin_not_account_used_balance(
    monkeypatch,
) -> None:
    monkeypatch.setattr(dashboard, "_trading_service", None)

    payload = dashboard._build_execution_account_status(
        "paper",
        paper_summary={"available_balance": 100.0, "positions": [{}]},
        okx_account={"free": 200.0, "used": 23.74, "total": 250.0, "equity": 260.0},
        pnl_summary={"open_positions": 1, "used_margin": 7.5},
    )

    assert payload["okx_used_balance"] == pytest.approx(23.74)
    assert payload["open_positions"] == 1
    assert payload["used_margin"] == pytest.approx(7.5)
    assert payload["position_margin_used"] == pytest.approx(7.5)
    assert payload["paper_execution_used_margin"] == pytest.approx(7.5)


def test_dashboard_execution_account_refuses_synthetic_balance_when_okx_missing(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        dashboard.settings,
        "execution_account_balances",
        {**dashboard.settings.execution_account_balances, "paper": 4000.0},
    )
    monkeypatch.setattr(dashboard, "_trading_service", None)

    payload = dashboard._build_execution_account_status(
        "paper",
        paper_summary={"available_balance": 4000.0, "equity": 4000.0, "positions": []},
        okx_account=None,
        pnl_summary={"total_pnl": 9.22, "today_total_pnl": 9.22},
    )

    assert payload["account_equity"] is None
    assert payload["allocated_balance"] is None
    assert payload["available_balance"] is None
    assert payload["total_pnl"] is None
    assert payload["cumulative_total_pnl"] is None
    assert payload["local_trade_total_pnl"] == 9.22
    assert payload["account_pnl_source"] == "okx_unavailable"
    assert payload["risk_paused"] is False


@pytest.mark.parametrize("mode", ["paper", "live"])
def test_dashboard_execution_account_distinguishes_verified_zero_from_unavailable(
    monkeypatch,
    mode,
) -> None:
    monkeypatch.setattr(dashboard, "_trading_service", None)
    snapshot = {"free": 0.0, "equity": 0.0, "total": 40.0, "verified": True}
    pnl_summary = {"today_equity_baseline": 40.0}

    zero = dashboard._build_execution_account_status(
        mode,
        okx_account=snapshot,
        pnl_summary=pnl_summary,
    )
    assert zero["account_equity"] == 0.0
    assert zero["available_balance"] == 0.0
    assert zero["today_equity_pnl"] == -40.0
    assert zero["balance_error"] is None

    stale = dashboard._build_execution_account_status(
        mode,
        okx_account={**snapshot, "stale": True, "stale_age_seconds": 12, "error": "timeout"},
        pnl_summary=pnl_summary,
    )
    assert stale["account_equity"] == 0.0
    assert stale["balance_snapshot_stale"] is True
    assert stale["balance_snapshot_age_seconds"] == 12
    assert stale["balance_error"] is None

    unavailable = dashboard._build_execution_account_status(
        mode,
        okx_account={"free": 0.0, "equity": 0.0, "verified": False, "error": "timeout"},
        pnl_summary={**pnl_summary, "phase3_equity_pnl": -40.0},
    )
    assert unavailable["available_balance"] is None
    assert unavailable["account_equity"] is None
    assert unavailable["today_equity_pnl"] is None
    assert unavailable["phase3_equity_pnl"] is None
    assert unavailable["balance_snapshot_stale"] is False
    assert unavailable["balance_error"]


def test_dashboard_execution_account_does_not_promote_local_trade_pnl_to_account_pnl(
    monkeypatch,
) -> None:
    monkeypatch.setattr(dashboard, "_trading_service", None)

    payload = dashboard._build_execution_account_status(
        "paper",
        paper_summary={"available_balance": 4000.0, "equity": 4000.0, "positions": []},
        okx_account={"free": 4998.15, "total": 4998.15, "equity": 4998.15},
        pnl_summary={
            "total_pnl": 9.22,
            "today_total_pnl": 9.22,
            "today_closed_realized_pnl": 1.23,
        },
    )

    assert payload["account_equity"] == 4998.15
    assert payload["total_pnl"] is None
    assert payload["today_total_pnl"] is None
    assert payload["cumulative_total_pnl"] is None
    assert payload["local_trade_total_pnl"] == 9.22
    assert payload["local_trade_today_pnl"] == 1.23


def test_dashboard_execution_account_uses_okx_equity_not_cash_for_today_pnl(
    monkeypatch,
) -> None:
    monkeypatch.setattr(dashboard, "_trading_service", None)

    payload = dashboard._build_execution_account_status(
        "paper",
        paper_summary={"available_balance": 4965.95, "positions": []},
        okx_account={
            "free": 4965.95,
            "used": 24.74,
            "total": 4990.70,
            "cash": 4991.26,
            "equity": 4990.70,
            "allocatable": 4990.70,
        },
        pnl_summary={"today_equity_baseline": 4990.90},
    )
    assert payload["account_equity"] == pytest.approx(4990.70)
    assert payload["okx_equity_balance"] == pytest.approx(4990.70)
    assert payload["today_equity_pnl"] == pytest.approx(-0.20)
    assert payload["today_total_pnl"] == pytest.approx(-0.20)


async def _seed_okx_position_history_rows(rows) -> None:
    async with get_session_ctx() as session:
        for row in rows:
            await upsert_okx_position_history_row(
                session,
                row,
                mode="paper",
                source="okx_settlement_fact_mirror",
                match_status="test_seed",
            )


def test_dashboard_execution_account_keeps_stale_cached_balance_usable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(dashboard, "_trading_service", None)

    payload = dashboard._build_execution_account_status(
        "paper",
        paper_summary={"available_balance": 100.0, "positions": []},
        okx_account={
            "free": 200.0,
            "used": 10.0,
            "total": 250.0,
            "cash": 250.0,
            "equity": 260.0,
            "allocatable": 260.0,
            "error": "OKX balance snapshot request timed out",
            "stale": True,
            "stale_age_seconds": 8.0,
        },
        pnl_summary={},
    )

    assert payload["account_equity"] == 260.0
    assert payload["available_balance"] == 200.0
    assert payload["balance_error"] is None
    assert payload["balance_warning"] == "OKX balance snapshot request timed out"
    assert payload["risk_paused"] is False


def test_dashboard_execution_account_classifies_okx_50001_as_temporary_warning(
    monkeypatch,
) -> None:
    monkeypatch.setattr(dashboard, "_trading_service", None)

    payload = dashboard._build_execution_account_status(
        "paper",
        okx_account={
            "free": 200.0,
            "used": 10.0,
            "total": 250.0,
            "cash": 250.0,
            "equity": 260.0,
            "allocatable": 260.0,
            "error": "OKX API error [50001]: Service temporarily unavailable. Please try again later.",
            "stale": True,
        },
        pnl_summary={},
    )

    assert payload["account_equity"] == 260.0
    assert payload["balance_error"] is None
    assert "50001" in payload["balance_warning"]
    assert "自动重试" in payload["balance_warning"]
    assert payload["risk_paused"] is False


def test_analysis_ml_signal_summary_excludes_heavy_diagnostics() -> None:
    summary = dashboard._analysis_ml_signal_summary(
        {
            "available": True,
            "primary_horizon_minutes": 15,
            "readiness": {"large_diagnostic": "x" * 10_000},
            "strategy_blueprint": {"large_policy": "x" * 10_000},
            "predictions": [
                {
                    "horizon_minutes": 15,
                    "best_side": "long",
                    "multitask_prediction": {"large_payload": "x" * 10_000},
                    "return_distribution_contract": {
                        "long": {
                            "raw_expected_return_pct": 0.01,
                            "objective_expected_return_pct": 0.008,
                            "unused_diagnostic": "x" * 10_000,
                        }
                    },
                }
            ],
        }
    )

    assert summary is not None
    assert "readiness" not in summary
    assert "strategy_blueprint" not in summary
    assert "multitask_prediction" not in summary["predictions"][0]
    assert summary["predictions"][0]["return_distribution_contract"]["long"] == {
        "raw_expected_return_pct": 0.01,
        "objective_expected_return_pct": 0.008,
    }


@pytest.mark.asyncio
async def test_dashboard_pnl_history_uses_only_okx_equity_snapshots(
    tmp_path,
    monkeypatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-pnl-history.db').as_posix()}",
    )
    await init_db()

    class PaperExecutor:
        async def get_account_summary(self, _model_name):
            raise AssertionError("pnl history must not read paper executor virtual balances")

    class TradingService:
        paper_executor = PaperExecutor()
        models = {"ensemble_trader": object()}

        def get_pnl_history(self):
            raise AssertionError("pnl history must not read in-memory local PnL")

    monkeypatch.setattr(dashboard, "_trading_service", TradingService())
    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    ExecutionEquitySnapshot(
                        mode="paper",
                        model_name="ensemble_trader",
                        snapshot_date="2026-06-28",
                        snapshot_at=datetime(2026, 6, 28, 0, 0, tzinfo=UTC),
                        equity=4998.15,
                        total_pnl=0.0,
                        realized_pnl=0.0,
                        unrealized_pnl=0.0,
                        source="okx_snapshot",
                    ),
                    ExecutionEquitySnapshot(
                        mode="paper",
                        model_name="ensemble_trader",
                        snapshot_date="2026-06-29",
                        snapshot_at=datetime(2026, 6, 29, 0, 0, tzinfo=UTC),
                        equity=5001.15,
                        total_pnl=0.0,
                        realized_pnl=0.0,
                        unrealized_pnl=0.0,
                        source="okx_snapshot",
                    ),
                ]
            )

        payload = await dashboard.get_pnl_history("paper")
        history = payload["history"]["ensemble_trader"]
    finally:
        await close_db()

    assert history["source"] == "okx_equity_snapshots"
    assert history["pnl_curve"] == [0.0, pytest.approx(0.060022)]


@pytest.mark.asyncio
async def test_dashboard_pnl_history_reports_temporary_database_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def failing_history(_mode: str) -> dict[str, list[dict[str, Any]]]:
        raise TimeoutError("simulated database timeout")

    monkeypatch.setattr(dashboard, "_build_okx_equity_pnl_history", failing_history)

    with pytest.raises(dashboard.HTTPException) as exc_info:
        await dashboard.get_pnl_history("paper")

    assert exc_info.value.status_code == 503
    assert "权益曲线暂时无法读取" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_dashboard_pnl_history_does_not_turn_database_timeout_into_empty_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import asynccontextmanager

    from db import session as session_module

    @asynccontextmanager
    async def failing_session():
        raise TimeoutError("simulated database timeout")
        yield None

    monkeypatch.setattr(session_module, "get_session_ctx", failing_session)

    with pytest.raises(TimeoutError, match="simulated database timeout"):
        await dashboard._build_okx_equity_pnl_history("paper")


@pytest.mark.asyncio
async def test_opening_funnel_limits_market_rows_before_position_rows(
    tmp_path,
    monkeypatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'opening-funnel.db').as_posix()}",
    )
    await init_db()

    try:
        now = datetime.now(UTC)
        async with get_session_ctx() as session:
            session.add_all(
                [
                    AIDecision(
                        model_name=ENSEMBLE_TRADER_NAME,
                        symbol=f"P{i}/USDT",
                        action="hold",
                        confidence=0.2,
                        analysis_type="position",
                        is_paper=True,
                        created_at=now,
                    )
                    for i in range(600)
                ]
            )
            session.add_all(
                [
                    AIDecision(
                        model_name=ENSEMBLE_TRADER_NAME,
                        symbol="BTC/USDT",
                        action="short",
                        confidence=0.72,
                        analysis_type="market",
                        is_paper=True,
                        was_executed=False,
                        execution_reason="entry_evidence_wait",
                        created_at=now,
                    ),
                    AIDecision(
                        model_name=ENSEMBLE_TRADER_NAME,
                        symbol="ETH/USDT",
                        action="long",
                        confidence=0.69,
                        analysis_type="entry_candidate",
                        is_paper=True,
                        was_executed=False,
                        execution_reason="expected_net_return_not_positive",
                        created_at=now,
                    ),
                ]
            )
            await session.flush()

        payload = await dashboard._build_opening_funnel_payload(
            mode="paper",
            hours=24,
            limit=500,
        )

        assert payload["sampled_decisions"] == 2
        assert payload["market_scans"] == 2
        assert payload["stages"]["ai_entry_signals"] == 2
        assert payload["bottleneck"] != "no_data"
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_model_contribution_stats_reports_lineage_gap_when_orders_lack_decision_id(
    tmp_path,
    monkeypatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'model-contribution-lineage.db').as_posix()}",
    )
    await init_db()

    try:
        now = datetime.now(UTC)
        async with get_session_ctx() as session:
            session.add(
                Position(
                    model_name="okx_authoritative_sync",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="long",
                    quantity=0.01,
                    entry_price=100.0,
                    current_price=110.0,
                    leverage=1.0,
                    unrealized_pnl=0.0,
                    realized_pnl=2.5,
                    settlement_status="reconciled",
                    is_open=False,
                    closed_at=now,
                    created_at=now,
                    entry_exchange_order_id="entry-ok",
                    close_exchange_order_id="close-ok",
                )
            )
            session.add(
                Order(
                    model_name=ENSEMBLE_TRADER_NAME,
                    execution_mode="paper",
                    symbol="BTC-USDT-SWAP",
                    side="buy",
                    order_type="market",
                    quantity=0.01,
                    price=100.0,
                    status="filled",
                    decision_id=None,
                    exchange_order_id="entry-ok",
                    filled_at=now,
                    created_at=now,
                )
            )

        payload = await dashboard.get_model_contribution_stats(mode="paper", days=7)
    finally:
        await close_db()

    assert payload["total_positions"] == 1
    assert payload["lineage"]["total_closed_positions"] == 1
    assert payload["lineage"]["filled_order_count"] == 1
    assert payload["lineage"]["orders_with_decision_id"] == 0
    assert payload["lineage"]["matched_position_count"] == 0
    assert payload["lineage"]["reason"] == "filled_orders_missing_decision_id"
    assert sum(int(row["count"]) for row in payload["stats"]) == 0


@pytest.mark.asyncio
async def test_model_contribution_stats_uses_okx_authoritative_order_decision_links(
    tmp_path,
    monkeypatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'model-contribution-okx-ledger.db').as_posix()}",
    )
    await init_db()

    try:
        now = datetime.now(UTC)
        async with get_session_ctx() as session:
            decision = AIDecision(
                model_name=ENSEMBLE_TRADER_NAME,
                symbol="BTC/USDT",
                action="long",
                confidence=0.82,
                position_size_pct=2.0,
                suggested_leverage=2.0,
                is_paper=True,
                was_executed=True,
                executed_at=now,
                execution_price=100.0,
                created_at=now,
                raw_llm_response={
                    "ml_signal": {
                        "available": True,
                        "predictions": [{"best_side": "long", "best_expected_return_pct": 1.2}],
                    }
                },
            )
            session.add(decision)
            await session.flush()
            session.add_all(
                [
                    Position(
                        model_name="okx_authoritative_sync",
                        execution_mode="paper",
                        symbol="BTC/USDT",
                        side="long",
                        quantity=0.01,
                        entry_price=100.0,
                        current_price=110.0,
                        leverage=1.0,
                        unrealized_pnl=0.0,
                        realized_pnl=2.5,
                        settlement_status="reconciled",
                        is_open=False,
                        closed_at=now,
                        created_at=now,
                        entry_exchange_order_id="entry-ok",
                        close_exchange_order_id="close-ok",
                    ),
                    Order(
                        model_name="okx_authoritative_sync",
                        execution_mode="paper",
                        symbol="BTC-USDT-SWAP",
                        side="buy",
                        order_type="market",
                        quantity=0.01,
                        price=100.0,
                        status="filled",
                        decision_id=int(decision.id),
                        exchange_order_id="entry-ok",
                        filled_at=now,
                        created_at=now,
                    ),
                ]
            )

        payload = await dashboard.get_model_contribution_stats(mode="paper", days=7)
    finally:
        await close_db()

    nonzero_rows = [row for row in payload["stats"] if int(row["count"]) > 0]
    assert payload["lineage"]["filled_order_count"] == 1
    assert payload["lineage"]["orders_with_decision_id"] == 1
    assert payload["lineage"]["matched_position_count"] == 1
    assert payload["lineage"]["reason"] == "ok"
    assert len(nonzero_rows) == 1
    assert nonzero_rows[0]["count"] == 1
    assert nonzero_rows[0]["pnl"] == pytest.approx(2.5)
    assert nonzero_rows[0]["profit_factor"] is None


@pytest.mark.asyncio
async def test_dashboard_execution_pnl_summary_gets_okx_equity_without_trading_service(
    tmp_path,
    monkeypatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-okx-equity.db').as_posix()}",
    )
    await init_db()

    async def okx_snapshot(_mode: str):
        return {"equity": 5001.0, "total": 5001.0, "free": 5001.0}

    monkeypatch.setattr(dashboard, "_trading_service", None)
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_snapshot_for_mode", okx_snapshot)
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value({})
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_open_position_symbols", lambda _mode: _async_value(set())
    )

    try:
        summary = await dashboard._get_execution_pnl_summary("paper")
    finally:
        await close_db()

    assert summary["today_equity_baseline"] == pytest.approx(5001.0)
    assert summary["today_equity_baseline_source"] == "okx_snapshot"
    assert summary["today_equity_pnl"] == pytest.approx(0.0)
    assert summary["today_total_pnl"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_execution_pnl_summary_includes_okx_authoritative_ledger_positions(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-okx-ledger-positions.db').as_posix()}",
    )
    await init_db()

    async def okx_snapshot(_mode: str):
        return {"equity": 4998.15, "total": 4998.15, "free": 4998.15}

    exchange_marks = {
        ("XPL/USDT", "short"): {
            "quantity": 120.0,
            "entry_price": 0.1019,
            "mark_price": 0.0985,
            "unrealized_pnl": 0.408,
            "margin": 3.94,
        }
    }

    monkeypatch.setattr(dashboard, "_trading_service", None)
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_snapshot_for_mode", okx_snapshot)
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value(exchange_marks)
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_open_position_symbols", lambda _mode: _async_value({"XPL/USDT"})
    )

    try:
        async with get_session_ctx() as session:
            act_entry_at = datetime(2026, 6, 28, 5, 0, 59, tzinfo=UTC)
            act_close_at = datetime(2026, 6, 28, 7, 46, 45, tzinfo=UTC)
            session.add_all(
                [
                    Position(
                        model_name="okx_authoritative_sync",
                        execution_mode="paper",
                        symbol="ACT/USDT",
                        side="short",
                        quantity=1270.0,
                        entry_price=0.01049,
                        current_price=0.00908,
                        leverage=3.0,
                        realized_pnl=1.77827305,
                        settlement_status="reconciled",
                        is_open=False,
                        entry_exchange_order_id="3695029485428248576",
                        close_exchange_order_id="3695363208212353024",
                        created_at=act_entry_at,
                        closed_at=act_close_at,
                    ),
                    Position(
                        model_name="okx_authoritative_sync",
                        execution_mode="paper",
                        symbol="XPL/USDT",
                        side="short",
                        quantity=120.0,
                        entry_price=0.1019,
                        current_price=0.0985,
                        leverage=3.0,
                        unrealized_pnl=0.408,
                        realized_pnl=0.0,
                        is_open=True,
                        entry_exchange_order_id="3694821774166036480",
                        created_at=datetime(2026, 6, 28, 3, 17, 49, tzinfo=UTC),
                    ),
                    _confirmed_okx_order(
                        symbol="ACT/USDT",
                        exchange_order_id="3695029485428248576",
                        side="sell",
                        quantity=1270.0,
                        price=0.01049,
                        filled_at=act_entry_at,
                        pnl=0.0,
                    ),
                    _confirmed_okx_order(
                        symbol="ACT/USDT",
                        exchange_order_id="3695363208212353024",
                        side="buy",
                        quantity=1270.0,
                        price=0.00908,
                        filled_at=act_close_at,
                        pnl=1.77827305,
                    ),
                ]
            )

        await _seed_okx_position_history_rows(
            [
                {
                    "instId": "ACT-USDT-SWAP",
                    "posId": "act-pos",
                    "posSide": "net",
                    "type": "2",
                    "openAvgPx": "0.01049",
                    "closeAvgPx": "0.00908",
                    "openMaxPos": "1270",
                    "closeTotalPos": "1270",
                    "realizedPnl": "1.77827305",
                    "pnl": "1.77827305",
                    "cTime": str(int(act_entry_at.timestamp() * 1000)),
                    "uTime": str(int(act_close_at.timestamp() * 1000)),
                }
            ]
        )
        summary = await dashboard._get_execution_pnl_summary("paper")
    finally:
        await close_db()

    assert summary["realized_profit"] == pytest.approx(1.77827305)
    assert summary["realized_loss"] == pytest.approx(0.0)
    assert summary["realized_pnl"] == pytest.approx(1.77827305)
    assert summary["open_positions"] == 1
    assert summary["unrealized_pnl"] == pytest.approx(0.408)
    assert summary["used_margin"] == pytest.approx(120.0 * 0.1019 / 3.0)


@pytest.mark.asyncio
async def test_display_open_positions_snapshot_groups_same_symbol_side_fragments(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-open-position-merge.db').as_posix()}",
    )
    await init_db()

    exchange_marks = {
        ("LAB/USDT", "short"): {
            "quantity": 11.0,
            "entry_price": 0.094,
            "mark_price": 0.091,
            "unrealized_pnl": 0.033,
            "margin": 0.35,
        }
    }

    monkeypatch.setattr(dashboard, "_data_service", None)
    monkeypatch.setattr(
        dashboard,
        "_get_exchange_position_mark_map",
        lambda _mode: _async_value(exchange_marks),
    )

    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    Position(
                        model_name="ensemble_trader",
                        execution_mode="paper",
                        symbol="LAB/USDT",
                        side="short",
                        quantity=5.0,
                        entry_price=0.1,
                        current_price=0.095,
                        leverage=3.0,
                        unrealized_pnl=0.025,
                        realized_pnl=0.0,
                        is_open=True,
                        entry_exchange_order_id="lab-entry-1",
                        created_at=datetime(2026, 6, 29, 8, 0, tzinfo=UTC),
                    ),
                    Position(
                        model_name="ensemble_trader",
                        execution_mode="paper",
                        symbol="LAB-USDT",
                        side="short",
                        quantity=6.0,
                        entry_price=0.09,
                        current_price=0.095,
                        leverage=3.0,
                        unrealized_pnl=-0.03,
                        realized_pnl=0.0,
                        is_open=True,
                        entry_exchange_order_id="lab-entry-2",
                        created_at=datetime(2026, 6, 29, 8, 1, tzinfo=UTC),
                    ),
                ]
            )
        positions = await dashboard._get_display_open_positions_snapshot("paper")
    finally:
        await close_db()

    assert len(positions) == 1
    row = positions[0]
    assert row["symbol"] == "LAB/USDT"
    assert row["side"] == "short"
    assert row["quantity"] == pytest.approx(11.0)
    assert row["entry_price"] == pytest.approx(0.094)
    assert row["unrealized_pnl"] == pytest.approx(0.033)
    assert row["local_quantity"] == pytest.approx(11.0)
    assert row["local_entry_price"] == pytest.approx((5.0 * 0.1 + 6.0 * 0.09) / 11.0)
    assert row["merged_local_position_count"] == 2
    assert len(row["local_position_ids"]) == 2


@pytest.mark.asyncio
async def test_execution_pnl_summary_does_not_use_local_open_position_when_okx_has_none(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-no-local-open-fallback.db').as_posix()}",
    )
    await init_db()

    async def okx_snapshot(_mode: str):
        return {"equity": 4998.15, "total": 4998.15, "free": 4998.15}

    monkeypatch.setattr(dashboard, "_trading_service", None)
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_snapshot_for_mode", okx_snapshot)
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value({})
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_open_position_symbols", lambda _mode: _async_value(set())
    )

    try:
        async with get_session_ctx() as session:
            session.add(
                Position(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="HOME/USDT",
                    side="long",
                    quantity=100.0,
                    entry_price=1.0,
                    current_price=1.2,
                    leverage=2.0,
                    unrealized_pnl=20.0,
                    realized_pnl=0.0,
                    is_open=True,
                    created_at=datetime(2026, 6, 28, 1, 0, tzinfo=UTC),
                )
            )

        summary = await dashboard._get_execution_pnl_summary("paper")
    finally:
        await close_db()

    assert summary["open_positions"] == 0
    assert summary["unrealized_pnl"] == 0.0
    assert summary["used_margin"] == 0.0
    assert summary["total_pnl"] == 0.0


@pytest.mark.asyncio
async def test_display_open_position_symbols_fall_back_to_local_when_okx_temporarily_unavailable(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-open-symbol-fallback.db').as_posix()}",
    )
    await init_db()

    monkeypatch.setattr(dashboard, "_trading_service", None)
    monkeypatch.setattr(dashboard, "_exchange_open_symbol_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_error_cache", {})
    dashboard._dashboard_okx_position_error_cache["paper"] = (
        datetime.now(UTC),
        "OKX 持仓响应超时，已优先返回缓存数据",
        None,
    )
    monkeypatch.setattr(
        dashboard,
        "_get_exchange_open_position_symbols",
        lambda _mode=None: _async_value(None),
    )

    try:
        async with get_session_ctx() as session:
            session.add(
                Position(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="FALL/USDT",
                    side="long",
                    quantity=12.0,
                    entry_price=1.0,
                    current_price=1.1,
                    leverage=2.0,
                    unrealized_pnl=1.2,
                    realized_pnl=0.0,
                    is_open=True,
                    created_at=datetime(2026, 7, 3, 1, 0, tzinfo=UTC),
                )
            )

        symbols = await dashboard._get_display_open_position_symbols("paper")
    finally:
        await close_db()

    assert symbols == {"FALL/USDT"}


@pytest.mark.asyncio
async def test_display_open_positions_snapshot_keeps_local_rows_when_okx_temporarily_unavailable(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-open-position-fallback.db').as_posix()}",
    )
    await init_db()

    monkeypatch.setattr(dashboard, "_trading_service", None)
    monkeypatch.setattr(dashboard, "_data_service", None)
    monkeypatch.setattr(dashboard, "_exchange_mark_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_error_cache", {})
    dashboard._dashboard_okx_position_error_cache["paper"] = (
        datetime.now(UTC),
        "OKX 持仓响应超时，已优先返回缓存数据",
        None,
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode=None: _async_value({})
    )

    try:
        async with get_session_ctx() as session:
            session.add(
                Position(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="HOME/USDT",
                    side="long",
                    quantity=100.0,
                    entry_price=1.0,
                    current_price=1.2,
                    leverage=2.0,
                    unrealized_pnl=20.0,
                    realized_pnl=0.0,
                    is_open=True,
                    created_at=datetime(2026, 7, 3, 1, 5, tzinfo=UTC),
                )
            )

        rows = await dashboard._get_display_open_positions_snapshot("paper")
    finally:
        await close_db()

    assert len(rows) == 1
    row = rows[0]
    assert row["symbol"] == "HOME/USDT"
    assert row["is_open"] is True
    assert row["exchange_synced"] is False
    assert row["exchange_temporarily_unavailable"] is True
    assert row["quantity"] == pytest.approx(100.0)
    assert row["unrealized_pnl"] == pytest.approx(20.0)


@pytest.mark.asyncio
async def test_execution_pnl_summary_uses_local_open_position_when_okx_temporarily_unavailable(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-local-open-fallback.db').as_posix()}",
    )
    await init_db()

    async def okx_snapshot(_mode: str):
        return {"equity": 4998.15, "total": 4998.15, "free": 4998.15}

    monkeypatch.setattr(dashboard, "_trading_service", None)
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_snapshot_for_mode", okx_snapshot)
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_error_cache", {})
    dashboard._dashboard_okx_position_error_cache["paper"] = (
        datetime.now(UTC),
        "OKX 持仓响应超时，已优先返回缓存数据",
        None,
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode=None: _async_value({})
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_open_position_symbols", lambda _mode=None: _async_value(None)
    )

    try:
        async with get_session_ctx() as session:
            session.add(
                Position(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="HOME/USDT",
                    side="long",
                    quantity=100.0,
                    entry_price=1.0,
                    current_price=1.2,
                    leverage=2.0,
                    unrealized_pnl=20.0,
                    realized_pnl=0.0,
                    is_open=True,
                    created_at=datetime(2026, 6, 28, 1, 0, tzinfo=UTC),
                )
            )

        summary = await dashboard._get_execution_pnl_summary("paper")
    finally:
        await close_db()

    assert summary["open_positions"] == 1
    assert summary["unrealized_pnl"] == pytest.approx(20.0)
    assert summary["used_margin"] == pytest.approx(50.0)
    assert summary["positions_snapshot_available"] is False
    assert summary["total_pnl"] is None
    assert summary["cumulative_total_pnl"] is None


@pytest.mark.asyncio
async def test_get_positions_open_only_keeps_local_rows_when_okx_temporarily_unavailable(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-get-positions-fallback.db').as_posix()}",
    )
    await init_db()

    monkeypatch.setattr(dashboard, "_trading_service", None)
    monkeypatch.setattr(dashboard, "_data_service", None)
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_error_cache", {})
    dashboard._dashboard_okx_position_error_cache["paper"] = (
        datetime.now(UTC),
        "OKX 持仓响应超时，已优先返回缓存数据",
        None,
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode=None: _async_value({})
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_open_position_symbols", lambda _mode=None: _async_value(None)
    )
    monkeypatch.setattr(dashboard, "_get_public_ticker_map", lambda _symbols: _async_value({}))

    try:
        async with get_session_ctx() as session:
            session.add(
                Position(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="KEEP/USDT",
                    side="short",
                    quantity=8.0,
                    entry_price=10.0,
                    current_price=9.5,
                    leverage=4.0,
                    unrealized_pnl=4.0,
                    realized_pnl=0.0,
                    is_open=True,
                    created_at=datetime(2026, 7, 3, 2, 0, tzinfo=UTC),
                )
            )

        payload = await dashboard.get_positions(mode="paper", open_only=True)
    finally:
        await close_db()

    assert payload["count"] == 1
    assert len(payload["positions"]) == 1
    row = payload["positions"][0]
    assert row["symbol"] == "KEEP/USDT"
    assert row["is_open"] is True
    assert row["exchange_synced"] is False
    assert row["exchange_temporarily_unavailable"] is True


@pytest.mark.asyncio
async def test_daily_pnl_records_include_okx_authoritative_ledger_positions(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dashboard, "datetime", _FixedDashboardDatetime)
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-daily-okx-ledger.db').as_posix()}",
    )
    await init_db()

    async def exchange_marks(_mode: str):
        return {}

    monkeypatch.setattr(dashboard, "_get_exchange_position_mark_map", exchange_marks)
    monkeypatch.setattr(
        dashboard, "_get_exchange_open_position_symbols", lambda _mode: _async_value(set())
    )
    act_entry_at = datetime(2026, 6, 28, 5, 0, 59, tzinfo=UTC)
    act_close_at = datetime(2026, 6, 28, 7, 46, 45, tzinfo=UTC)

    async def official_position_history_rows(*_args, **_kwargs):
        return [
            {
                "instId": "ACT-USDT-SWAP",
                "posId": "act-pos",
                "posSide": "net",
                "openAvgPx": "0.01049",
                "closeAvgPx": "0.00908",
                "openMaxPos": "1270",
                "closeTotalPos": "1270",
                "realizedPnl": "1.77827305",
                "pnl": "1.77827305",
                "fundingFee": "0",
                "type": "2",
                "cTime": str(int(act_entry_at.timestamp() * 1000)),
                "uTime": str(int(act_close_at.timestamp() * 1000)),
            }
        ]

    monkeypatch.setattr(
        dashboard,
        "_dashboard_okx_position_history_rows",
        official_position_history_rows,
    )
    await _seed_okx_position_history_rows(await official_position_history_rows())

    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    Position(
                        model_name="okx_authoritative_sync",
                        execution_mode="paper",
                        symbol="ACT/USDT",
                        side="short",
                        quantity=1270.0,
                        entry_price=0.01049,
                        current_price=0.00908,
                        leverage=3.0,
                        realized_pnl=1.77827305,
                        settlement_status="reconciled",
                        is_open=False,
                        entry_exchange_order_id="3695029485428248576",
                        close_exchange_order_id="3695363208212353024",
                        created_at=act_entry_at,
                        closed_at=act_close_at,
                    ),
                    _confirmed_okx_order(
                        symbol="ACT/USDT",
                        exchange_order_id="3695029485428248576",
                        side="sell",
                        quantity=1270.0,
                        price=0.01049,
                        filled_at=act_entry_at,
                    ),
                    _confirmed_okx_order(
                        symbol="ACT/USDT",
                        exchange_order_id="3695363208212353024",
                        side="buy",
                        quantity=1270.0,
                        price=0.00908,
                        filled_at=act_close_at,
                        pnl=1.77827305,
                    ),
                ]
            )

        payload = await dashboard.get_daily_pnl_records(mode="paper", days=30)
    finally:
        await close_db()

    act_day = next(row for row in payload["records"] if row["date"] == "2026-06-28")
    assert act_day["trade_count"] == 1
    assert act_day["realized_profit"] == pytest.approx(1.77827305)
    assert act_day["realized_pnl"] == pytest.approx(1.77827305)
    assert act_day["symbols"] == ["ACT/USDT"]


@pytest.mark.asyncio
async def test_dashboard_position_history_fetch_does_not_send_dirty_local_pos_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from services import okx_native_facts

    captured: dict[str, object] = {}

    class FakeFactsClient:
        def __init__(self, _executor):
            pass

        async def fetch_position_history_rows(self, **kwargs):
            captured.update(kwargs)
            return [
                {
                    "instId": "BAND-USDT-SWAP",
                    "posId": "3714144287308087298",
                    "cTime": "1783192525444",
                    "uTime": "1783275756951",
                    "realizedPnl": "1.23",
                }
            ]

    monkeypatch.setattr(dashboard, "_dashboard_heavy_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_heavy_cache_locks", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_executor_for_mode", lambda _mode: object())
    monkeypatch.setattr(okx_native_facts, "OkxNativeFactsClient", FakeFactsClient)

    rows = await dashboard._dashboard_okx_position_history_rows(
        mode="paper",
        closed_rows=[
            SimpleNamespace(
                okx_pos_id="band-pos-3714144287308087298",
                okx_inst_id="BAND-USDT-SWAP",
                symbol="BAND/USDT",
                created_at=datetime(2026, 7, 5, 1, 0, tzinfo=UTC),
                closed_at=datetime(2026, 7, 5, 2, 0, tzinfo=UTC),
            )
        ],
    )

    assert rows and rows[0]["posId"] == "3714144287308087298"
    assert captured["pos_ids"] is None
    assert captured["inst_ids"] is None


@pytest.mark.asyncio
async def test_daily_pnl_records_include_phase3_closed_position_even_if_opened_before_phase3(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dashboard, "datetime", _FixedDashboardDatetime)
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-daily-okx-closed-window.db').as_posix()}",
    )
    await init_db()

    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value({})
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_open_position_symbols", lambda _mode: _async_value(set())
    )
    act_entry_at = datetime(2026, 6, 27, 15, 59, 59, tzinfo=UTC)
    act_close_at = datetime(2026, 6, 28, 5, 0, 59, tzinfo=UTC)

    async def official_position_history_rows(*_args, **_kwargs):
        return [
            {
                "instId": "ACT-USDT-SWAP",
                "posId": "act-pos",
                "posSide": "net",
                "openAvgPx": "0.01049",
                "closeAvgPx": "0.00908",
                "openMaxPos": "1270",
                "closeTotalPos": "1270",
                "realizedPnl": "1.77827305",
                "pnl": "1.77827305",
                "fundingFee": "0",
                "type": "2",
                "cTime": str(int(act_entry_at.timestamp() * 1000)),
                "uTime": str(int(act_close_at.timestamp() * 1000)),
            }
        ]

    monkeypatch.setattr(
        dashboard,
        "_dashboard_okx_position_history_rows",
        official_position_history_rows,
    )
    await _seed_okx_position_history_rows(await official_position_history_rows())

    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    Position(
                        model_name="okx_authoritative_sync",
                        execution_mode="paper",
                        symbol="ACT/USDT",
                        side="short",
                        quantity=1270.0,
                        entry_price=0.01049,
                        current_price=0.00908,
                        leverage=3.0,
                        realized_pnl=1.77827305,
                        settlement_status="reconciled",
                        is_open=False,
                        entry_exchange_order_id="3695029485428248576",
                        close_exchange_order_id="3695363208212353024",
                        created_at=act_entry_at,
                        closed_at=act_close_at,
                    ),
                    _confirmed_okx_order(
                        symbol="ACT/USDT",
                        exchange_order_id="3695029485428248576",
                        side="sell",
                        quantity=1270.0,
                        price=0.01049,
                        filled_at=act_entry_at,
                    ),
                    _confirmed_okx_order(
                        symbol="ACT/USDT",
                        exchange_order_id="3695363208212353024",
                        side="buy",
                        quantity=1270.0,
                        price=0.00908,
                        filled_at=act_close_at,
                        pnl=1.77827305,
                    ),
                ]
            )

        payload = await dashboard.get_daily_pnl_records(mode="paper", days=30)
    finally:
        await close_db()

    act_day = next(row for row in payload["records"] if row["date"] == "2026-06-28")
    assert act_day["trade_count"] == 1
    assert act_day["realized_profit"] == pytest.approx(1.77827305)
    assert act_day["symbols"] == ["ACT/USDT"]


@pytest.mark.asyncio
async def test_daily_pnl_records_exclude_local_position_without_okx_confirmed_orders(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dashboard, "datetime", _FixedDashboardDatetime)
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-daily-local-only.db').as_posix()}",
    )
    await init_db()

    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value({})
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_open_position_symbols", lambda _mode: _async_value(set())
    )

    try:
        async with get_session_ctx() as session:
            session.add(
                Position(
                    model_name="okx_authoritative_sync",
                    execution_mode="paper",
                    symbol="FAKE/USDT",
                    side="long",
                    quantity=100.0,
                    entry_price=1.0,
                    current_price=1.1,
                    leverage=3.0,
                    realized_pnl=10.0,
                    is_open=False,
                    entry_exchange_order_id="local-entry",
                    close_exchange_order_id="local-close",
                    created_at=datetime(2026, 6, 28, 5, 0, tzinfo=UTC),
                    closed_at=datetime(2026, 6, 28, 6, 0, tzinfo=UTC),
                )
            )

        payload = await dashboard.get_daily_pnl_records(mode="paper", days=30)
    finally:
        await close_db()

    day = next(row for row in payload["records"] if row["date"] == "2026-06-28")
    assert day["trade_count"] == 0
    assert day["realized_pnl"] == 0.0
    assert day["symbols"] == []


@pytest.mark.asyncio
async def test_daily_pnl_records_show_order_count_without_closed_position(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            value = cls(2026, 7, 3, 12, 0, tzinfo=tz or UTC)
            return value

    monkeypatch.setattr(dashboard, "datetime", FrozenDatetime)
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-daily-order-count.db').as_posix()}",
    )
    await init_db()

    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value({})
    )
    monkeypatch.setattr(
        dashboard,
        "_get_exchange_open_position_symbols",
        lambda _mode: _async_value(set()),
    )

    try:
        async with get_session_ctx() as session:
            session.add(
                _confirmed_okx_order(
                    symbol="BTC/USDT",
                    exchange_order_id="order-only-entry",
                    side="buy",
                    quantity=0.001,
                    price=61805.2,
                    filled_at=datetime(2026, 7, 3, 8, 51, tzinfo=UTC),
                )
            )

        payload = await dashboard.get_daily_pnl_records(mode="paper", days=180)
    finally:
        await close_db()

    day = next(row for row in payload["records"] if row["date"] == "2026-07-03")
    assert day["trade_count"] == 0
    assert day["filled_order_count"] == 1
    assert day["order_count"] == 1
    assert day["order_buy_count"] == 1
    assert day["realized_pnl"] == 0.0
    assert day["symbols"] == []
    assert len(day["order_details"]) == 1
    assert day["order_details"][0]["exchange_order_id"] == "order-only-entry"


@pytest.mark.asyncio
async def test_daily_pnl_records_do_not_emit_future_rows_after_phase3_clamp(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-daily-window.db').as_posix()}",
    )
    await init_db()

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            value = cls(2026, 6, 29, 1, 0, tzinfo=tz or UTC)
            return value

    monkeypatch.setattr(dashboard, "datetime", FrozenDatetime)
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value({})
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_open_position_symbols", lambda _mode: _async_value(set())
    )

    try:
        payload = await dashboard.get_daily_pnl_records(mode="paper", days=30)
    finally:
        await close_db()

    assert payload["start_date"] == "2026-06-28"
    assert payload["end_date"] == "2026-06-29"
    assert [row["date"] for row in payload["records"]] == ["2026-06-29", "2026-06-28"]


@pytest.mark.asyncio
async def test_daily_pnl_today_row_keeps_okx_equity_as_diagnostic_only(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-daily-current-okx.db').as_posix()}",
    )
    await init_db()

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 6, 29, 12, 0, tzinfo=tz or UTC)

    async def okx_snapshot(_mode: str):
        return {"equity": 4997.95, "total": 4997.95, "free": 4931.0}

    monkeypatch.setattr(dashboard, "datetime", FrozenDatetime)
    exchange_marks = {
        ("BTC/USDT", "long"): {
            "quantity": 1.0,
            "entry_price": 100.0,
            "mark_price": 92.25,
            "unrealized_pnl": -7.75,
        }
    }
    monkeypatch.setattr(
        dashboard,
        "_get_exchange_position_mark_map",
        lambda _mode: _async_value(exchange_marks),
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_open_position_symbols", lambda _mode: _async_value(set())
    )
    monkeypatch.setattr(dashboard, "_get_dashboard_okx_account_snapshot", okx_snapshot)

    try:
        async with get_session_ctx() as session:
            session.add(
                ExecutionEquitySnapshot(
                    mode="paper",
                    model_name="ensemble_trader",
                    snapshot_date="2026-06-29",
                    snapshot_at=datetime(2026, 6, 28, 16, 0, tzinfo=UTC),
                    equity=4999.58,
                    source="okx_snapshot",
                )
            )
        payload = await dashboard.get_daily_pnl_records(mode="paper", days=3)
    finally:
        await close_db()

    today = next(row for row in payload["records"] if row["date"] == "2026-06-29")
    assert today["okx_equity"] == pytest.approx(4997.95)
    assert today["okx_equity_source"] == "okx_current_balance"
    assert today["okx_today_baseline_equity"] == pytest.approx(4999.58)
    assert today["okx_current_equity"] == pytest.approx(4997.95)
    assert today["okx_equity_pnl_source"] == "current_equity_minus_today_baseline"
    assert today["okx_equity_pnl"] == pytest.approx(-1.63)
    assert today["okx_cumulative_equity_pnl"] == pytest.approx(-1.63)
    assert today["total_pnl"] == pytest.approx(-7.75)
    assert today["daily_total_pnl"] == pytest.approx(-7.75)
    assert today["cumulative_total_pnl"] == pytest.approx(-7.75)
    assert today["daily_settled_profit"] == pytest.approx(0.0)
    assert today["daily_settled_loss"] == pytest.approx(0.0)
    assert today["daily_settled_pnl"] == pytest.approx(0.0)
    assert today["current_unsettled_pnl"] == pytest.approx(-7.75)
    assert today["unrealized_pnl"] == pytest.approx(-7.75)


def test_daily_pnl_displayed_total_matches_visible_components() -> None:
    settled_profit = 45.21
    settled_loss = -16.78
    current_unsettled = -7.75

    daily_total, cumulative_total = dashboard._daily_pnl_component_totals(
        daily_settled_pnl=settled_profit + settled_loss,
        cumulative_settled_pnl=-10.83 + settled_profit + settled_loss,
        current_unsettled_pnl=current_unsettled,
    )

    assert daily_total == pytest.approx(20.68)
    assert cumulative_total == pytest.approx(9.85)


@pytest.mark.asyncio
async def test_daily_pnl_assigns_midnight_equity_change_to_completed_beijing_day(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-daily-equity-date.db').as_posix()}",
    )
    await init_db()

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 6, 30, 12, 0, tzinfo=tz or UTC)

    async def okx_snapshot(_mode: str):
        return {"equity": 5015.0, "total": 5015.0, "free": 4900.0}

    monkeypatch.setattr(dashboard, "datetime", FrozenDatetime)
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value({})
    )
    monkeypatch.setattr(
        dashboard, "_get_exchange_open_position_symbols", lambda _mode: _async_value(set())
    )
    monkeypatch.setattr(dashboard, "_get_dashboard_okx_account_snapshot", okx_snapshot)

    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    ExecutionEquitySnapshot(
                        mode="paper",
                        model_name="ensemble_trader",
                        snapshot_date="2026-06-28",
                        snapshot_at=datetime(2026, 6, 27, 16, 0, tzinfo=UTC),
                        equity=5000.0,
                        source="okx_snapshot",
                    ),
                    ExecutionEquitySnapshot(
                        mode="paper",
                        model_name="ensemble_trader",
                        snapshot_date="2026-06-29",
                        snapshot_at=datetime(2026, 6, 28, 16, 0, tzinfo=UTC),
                        equity=4990.0,
                        source="okx_snapshot",
                    ),
                    ExecutionEquitySnapshot(
                        mode="paper",
                        model_name="ensemble_trader",
                        snapshot_date="2026-06-30",
                        snapshot_at=datetime(2026, 6, 29, 16, 0, tzinfo=UTC),
                        equity=5010.0,
                        source="okx_snapshot",
                    ),
                ]
            )
        payload = await dashboard.get_daily_pnl_records(mode="paper", days=3)
    finally:
        await close_db()

    rows = {row["date"]: row for row in payload["records"]}
    assert rows["2026-06-28"]["okx_equity_pnl"] == pytest.approx(-10.0)
    assert rows["2026-06-28"]["okx_equity_pnl_source"] == (
        "next_beijing_midnight_minus_day_baseline"
    )
    assert rows["2026-06-29"]["okx_equity_pnl"] == pytest.approx(20.0)
    assert rows["2026-06-30"]["okx_equity_pnl"] == pytest.approx(5.0)
    assert rows["2026-06-28"]["current_unsettled_pnl"] is None
    assert rows["2026-06-29"]["current_unsettled_pnl"] is None
    assert rows["2026-06-30"]["current_unsettled_pnl"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_daily_pnl_cumulative_equity_keeps_first_real_snapshot_outside_view(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-daily-stable-equity-start.db').as_posix()}",
    )
    await init_db()

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 7, 30, 12, 0, tzinfo=tz or UTC)

    async def okx_snapshot(_mode: str):
        return {"equity": 122.0, "total": 122.0, "free": 100.0}

    monkeypatch.setattr(dashboard, "datetime", FrozenDatetime)
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value({})
    )
    monkeypatch.setattr(
        dashboard,
        "_get_exchange_open_position_symbols",
        lambda _mode: _async_value(set()),
    )
    monkeypatch.setattr(dashboard, "_get_dashboard_okx_account_snapshot", okx_snapshot)

    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    ExecutionEquitySnapshot(
                        mode="paper",
                        model_name="ensemble_trader",
                        snapshot_date=day,
                        snapshot_at=at,
                        equity=equity,
                        source="okx_snapshot",
                    )
                    for day, at, equity in (
                        ("2026-07-24", datetime(2026, 7, 23, 16, 15, tzinfo=UTC), 100.0),
                        ("2026-07-28", datetime(2026, 7, 27, 16, 0, tzinfo=UTC), 110.0),
                        ("2026-07-29", datetime(2026, 7, 28, 16, 0, tzinfo=UTC), 115.0),
                        ("2026-07-30", datetime(2026, 7, 29, 16, 0, tzinfo=UTC), 120.0),
                    )
                ]
            )
        payload = await dashboard.get_daily_pnl_records(mode="paper", days=3)
    finally:
        await close_db()

    rows = {row["date"]: row for row in payload["records"]}
    assert payload["start_date"] == "2026-07-28"
    assert payload["okx_equity_series_start_date"] == "2026-07-24"
    assert payload["okx_equity_series_complete"] is False
    assert rows["2026-07-28"]["okx_cumulative_equity_pnl"] == pytest.approx(15.0)
    assert rows["2026-07-30"]["okx_cumulative_equity_pnl"] == pytest.approx(22.0)


@pytest.mark.asyncio
async def test_opening_funnel_excludes_observation_only_direction_from_entry_conversion(
    tmp_path,
    monkeypatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'opening-funnel-analysis-only.db').as_posix()}",
    )
    await init_db()

    try:
        now = datetime.now(UTC)
        async with get_session_ctx() as session:
            session.add(
                AIDecision(
                    model_name=ENSEMBLE_TRADER_NAME,
                    symbol="GPS/USDT",
                    action="long",
                    confidence=0.76,
                    analysis_type="market",
                    is_paper=True,
                    was_executed=False,
                    execution_reason="观察覆盖候选未获得交易权限",
                    raw_llm_response={
                        "market_analysis_only": True,
                        "market_analysis_only_contract": {
                            "selected_for_market_analysis": True,
                            "entry_permission": False,
                        },
                    },
                    created_at=now,
                )
            )

        payload = await dashboard._build_opening_funnel_payload(
            mode="paper",
            hours=24,
            limit=500,
        )

        assert payload["market_scans"] == 1
        assert payload["stages"]["ai_entry_signals"] == 0
        assert payload["stages"]["analysis_only_signals"] == 1
        assert payload["executable_entry_signals"] == 0
        assert payload["rates"]["order_rate"] == 0.0
        assert payload["bottleneck"] == "analysis_only"
        assert payload["recent_blocked"] == []
        assert payload["top_symbols"][0]["observations"] == 1
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_opening_funnel_reports_selected_training_shadow_separately(
    tmp_path,
    monkeypatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'opening-funnel-shadow-training.db').as_posix()}",
    )
    await init_db()

    try:
        now = datetime.now(UTC)
        async with get_session_ctx() as session:
            session.add(
                AIDecision(
                    model_name=ENSEMBLE_TRADER_NAME,
                    symbol="XRP/USDT",
                    action="hold",
                    confidence=0.61,
                    analysis_type="market",
                    is_paper=True,
                    was_executed=False,
                    raw_llm_response={
                        "paper_trade_selection": {
                            "selected": True,
                            "selected_side": "short",
                            "selection_reason": "paper_training_entry",
                        },
                        "normal_paper_trade": {
                            "authorized": False,
                            "paper_training_only": True,
                        },
                    },
                    created_at=now,
                )
            )

        payload = await dashboard._build_opening_funnel_payload(
            mode="paper",
            hours=24,
            limit=500,
        )

        assert payload["market_scans"] == 1
        assert payload["executable_entry_signals"] == 0
        assert payload["shadow_training_signals"] == 1
        assert payload["stages"]["shadow_training_signals"] == 1
        assert payload["entry_funnel_reasons"]["shadow_training"] == 1
        assert payload["bottleneck"] == "shadow_training"
        assert payload["recent_blocked"][0]["reason_bucket"] == "shadow_training"
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_opening_funnel_classifies_each_rows_own_raw_payload(
    tmp_path,
    monkeypatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'opening-funnel-row-payloads.db').as_posix()}",
    )
    await init_db()

    try:
        now = datetime.now(UTC)
        async with get_session_ctx() as session:
            session.add_all(
                [
                    AIDecision(
                        model_name=ENSEMBLE_TRADER_NAME,
                        symbol="XRP/USDT",
                        action="hold",
                        confidence=0.61,
                        analysis_type="market",
                        is_paper=True,
                        was_executed=False,
                        raw_llm_response={
                            "paper_trade_selection": {
                                "selected": True,
                                "selection_reason": "paper_training_entry",
                            },
                            "normal_paper_trade": {
                                "authorized": False,
                                "paper_training_only": True,
                            },
                        },
                        created_at=now,
                    ),
                    AIDecision(
                        model_name=ENSEMBLE_TRADER_NAME,
                        symbol="BTC/USDT",
                        action="hold",
                        confidence=0.59,
                        analysis_type="market",
                        is_paper=True,
                        was_executed=False,
                        raw_llm_response={},
                        created_at=now,
                    ),
                ]
            )

        payload = await dashboard._build_opening_funnel_payload(
            mode="paper",
            hours=24,
            limit=500,
        )

        assert payload["market_scans"] == 2
        assert payload["entry_funnel_reasons"]["shadow_training"] == 1
        assert payload["entry_funnel_reasons"]["no_candidate"] == 1
        assert payload["bottleneck"] == "shadow_training"
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_daily_pnl_shows_linked_entry_and_close_activity_before_settlement(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-daily-position-activity.db').as_posix()}",
    )
    await init_db()

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 7, 26, 12, 0, tzinfo=tz or UTC)

    async def okx_snapshot(_mode: str):
        return {}

    monkeypatch.setattr(dashboard, "datetime", FrozenDatetime)
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value({})
    )
    monkeypatch.setattr(
        dashboard,
        "_get_exchange_open_position_symbols",
        lambda _mode: _async_value(set()),
    )
    monkeypatch.setattr(dashboard, "_get_dashboard_okx_account_snapshot", okx_snapshot)
    opened_at = datetime(2026, 7, 26, 1, 0, tzinfo=UTC)
    closed_at = datetime(2026, 7, 26, 2, 0, tzinfo=UTC)

    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    Position(
                        model_name=ENSEMBLE_TRADER_NAME,
                        execution_mode="paper",
                        symbol="DOT/USDT",
                        side="long",
                        quantity=1.0,
                        entry_price=0.82,
                        current_price=0.83,
                        realized_pnl=0.0,
                        settlement_status="settlement_quarantined",
                        is_open=False,
                        entry_exchange_order_id="dot-entry",
                        close_exchange_order_id="dot-close",
                        created_at=opened_at,
                        closed_at=closed_at,
                    ),
                    _confirmed_okx_order(
                        symbol="DOT/USDT",
                        exchange_order_id="dot-entry",
                        side="buy",
                        quantity=1.0,
                        price=0.82,
                        filled_at=opened_at,
                    ),
                    _confirmed_okx_order(
                        symbol="DOT/USDT",
                        exchange_order_id="dot-close",
                        side="sell",
                        quantity=1.0,
                        price=0.83,
                        filled_at=closed_at,
                        pnl=0.01,
                    ),
                ]
            )
        payload = await dashboard.get_daily_pnl_records(mode="paper", days=1)
    finally:
        await close_db()

    day = payload["records"][0]
    assert day["filled_order_count"] == 2, day
    assert day["entry_filled_order_count"] == 1
    assert day["close_filled_order_count"] == 1
    assert day["trade_count"] == 0
    assert day["settled_close_count"] == 0
    assert day["pending_settlement_close_count"] == 1
    assert {tuple(item["position_roles"]) for item in day["order_details"]} == {
        ("entry",),
        ("close",),
    }


@pytest.mark.asyncio
async def test_daily_pnl_records_use_grouped_okx_ledger_not_raw_position_rows(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-daily-ledger-no-double-count.db').as_posix()}",
    )
    await init_db()

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 7, 2, 12, 0, tzinfo=tz or UTC)

    monkeypatch.setattr(dashboard, "datetime", FrozenDatetime)
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value({})
    )
    monkeypatch.setattr(
        dashboard,
        "_get_exchange_open_position_symbols",
        lambda _mode: _async_value(set()),
    )
    opened_at = datetime(2026, 7, 1, 6, 10, tzinfo=UTC)
    closed_at = datetime(2026, 7, 1, 7, 10, tzinfo=UTC)

    async def official_position_history_rows(*_args, **_kwargs):
        return [
            {
                "instId": "AI16Z-USDT-SWAP",
                "posId": "ai16z-pos-1",
                "posSide": "net",
                "openAvgPx": "0.1",
                "closeAvgPx": "0.1793794089",
                "openMaxPos": "100",
                "closeTotalPos": "100",
                "realizedPnl": "7.93794089",
                "pnl": "7.93794089",
                "fundingFee": "0",
                "type": "2",
                "cTime": str(int(opened_at.timestamp() * 1000)),
                "uTime": str(int(closed_at.timestamp() * 1000)),
            }
        ]

    monkeypatch.setattr(
        dashboard,
        "_dashboard_okx_position_history_rows",
        official_position_history_rows,
    )
    await _seed_okx_position_history_rows(await official_position_history_rows())

    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    Position(
                        model_name="ensemble_trader",
                        execution_mode="paper",
                        symbol="AI16Z/USDT",
                        side="long",
                        quantity=100.0,
                        entry_price=0.1,
                        current_price=0.251136,
                        leverage=3.0,
                        realized_pnl=15.1136,
                        settlement_status="reconciled",
                        is_open=False,
                        okx_inst_id="AI16Z-USDT-SWAP",
                        okx_pos_id="ai16z-pos-1",
                        entry_exchange_order_id="ai16z-entry",
                        close_exchange_order_id="ai16z-close",
                        created_at=opened_at,
                        closed_at=closed_at,
                    ),
                    Position(
                        model_name="okx_authoritative_sync",
                        execution_mode="paper",
                        symbol="AI16Z/USDT",
                        side="long",
                        quantity=100.0,
                        entry_price=0.1,
                        current_price=0.1793794089,
                        leverage=3.0,
                        realized_pnl=7.93794089,
                        settlement_status="reconciled",
                        is_open=False,
                        okx_inst_id="AI16Z-USDT-SWAP",
                        okx_pos_id="ai16z-pos-1",
                        entry_exchange_order_id="ai16z-entry",
                        close_exchange_order_id="ai16z-close",
                        created_at=opened_at,
                        closed_at=closed_at,
                    ),
                    _confirmed_okx_order(
                        symbol="AI16Z/USDT",
                        exchange_order_id="ai16z-entry",
                        side="buy",
                        quantity=100.0,
                        price=0.1,
                        filled_at=opened_at,
                    ),
                    _confirmed_okx_order(
                        symbol="AI16Z/USDT",
                        exchange_order_id="ai16z-close",
                        side="sell",
                        quantity=100.0,
                        price=0.1793794089,
                        filled_at=closed_at,
                        pnl=7.93794089,
                    ),
                ]
            )

        payload = await dashboard.get_daily_pnl_records(mode="paper", days=7)
    finally:
        await close_db()

    day = next(row for row in payload["records"] if row["date"] == "2026-07-01")
    assert day["trade_count"] == 1
    assert day["win_count"] == 1
    assert day["loss_count"] == 0
    assert day["realized_profit"] == pytest.approx(7.93794089)
    assert day["realized_pnl"] == pytest.approx(7.93794089)
    assert day["symbols"] == ["AI16Z/USDT"]
    assert len(day["position_details"]) == 1
    assert day["position_details"][0]["pnl_source"] == "okx_position_history_realized_pnl"
    assert day["position_details"][0]["position_ids"]
    assert day["symbol_pnl"][0]["realized_pnl"] == pytest.approx(7.93794089)


@pytest.mark.asyncio
async def test_daily_pnl_records_include_final_settlement_snapshots(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / 'dashboard-daily-final-settlement.db').as_posix()}",
    )
    await init_db()

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 7, 6, 12, 0, tzinfo=tz or UTC)

    async def okx_snapshot(_mode: str):
        return {}

    monkeypatch.setattr(dashboard, "datetime", FrozenDatetime)
    monkeypatch.setattr(
        dashboard, "_get_exchange_position_mark_map", lambda _mode: _async_value({})
    )
    monkeypatch.setattr(
        dashboard,
        "_get_exchange_open_position_symbols",
        lambda _mode: _async_value(set()),
    )
    monkeypatch.setattr(dashboard, "_get_dashboard_okx_account_snapshot", okx_snapshot)
    pros_opened = datetime(2026, 7, 5, 1, 0, tzinfo=UTC)
    pros_closed = datetime(2026, 7, 5, 7, 19, tzinfo=UTC)
    met_opened = datetime(2026, 7, 5, 2, 0, tzinfo=UTC)
    met_closed = datetime(2026, 7, 5, 5, 45, tzinfo=UTC)

    async def official_position_history_rows(*_args, **_kwargs):
        return [
            {
                "instId": "PROS-USDT-SWAP",
                "posId": "pros-pos",
                "posSide": "net",
                "openAvgPx": "0.42943636",
                "closeAvgPx": "0.487",
                "openMaxPos": "77",
                "closeTotalPos": "77",
                "realizedPnl": "4.3971172",
                "pnl": "4.4324",
                "fundingFee": "0",
                "type": "2",
                "cTime": str(int(pros_opened.timestamp() * 1000)),
                "uTime": str(int(pros_closed.timestamp() * 1000)),
            },
            {
                "instId": "MET-USDT-SWAP",
                "posId": "met-pos",
                "posSide": "net",
                "openAvgPx": "10.0",
                "closeAvgPx": "11.0",
                "openMaxPos": "3",
                "closeTotalPos": "3",
                "realizedPnl": "-3.3",
                "pnl": "-3.0",
                "fundingFee": "0",
                "type": "2",
                "cTime": str(int(met_opened.timestamp() * 1000)),
                "uTime": str(int(met_closed.timestamp() * 1000)),
            },
        ]

    monkeypatch.setattr(
        dashboard,
        "_dashboard_okx_position_history_rows",
        official_position_history_rows,
    )
    await _seed_okx_position_history_rows(await official_position_history_rows())

    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    Position(
                        model_name=ENSEMBLE_TRADER_NAME,
                        execution_mode="paper",
                        symbol="PROS/USDT",
                        side="long",
                        quantity=77.0,
                        entry_price=0.42943636,
                        current_price=0.487,
                        leverage=1.0,
                        realized_pnl=4.3971172,
                        close_fill_pnl=4.4324,
                        entry_fee=0.0165333,
                        close_fee=0.0187495,
                        funding_fee=0.0,
                        settlement_status="reconciled",
                        settlement_source="okx_stored_linked_close_orders",
                        is_open=False,
                        okx_inst_id="PROS-USDT-SWAP",
                        entry_exchange_order_id="pros-entry",
                        close_exchange_order_id="pros-close",
                        created_at=pros_opened,
                        closed_at=pros_closed,
                    ),
                    Position(
                        model_name=ENSEMBLE_TRADER_NAME,
                        execution_mode="paper",
                        symbol="MET/USDT",
                        side="short",
                        quantity=3.0,
                        entry_price=10.0,
                        current_price=11.0,
                        leverage=1.0,
                        realized_pnl=-3.3,
                        close_fill_pnl=-3.0,
                        entry_fee=0.1,
                        close_fee=0.2,
                        funding_fee=0.0,
                        settlement_status="reconciled",
                        is_open=False,
                        okx_inst_id="MET-USDT-SWAP",
                        entry_exchange_order_id="met-entry",
                        close_exchange_order_id="met-close",
                        created_at=met_opened,
                        closed_at=met_closed,
                    ),
                    Position(
                        model_name=ENSEMBLE_TRADER_NAME,
                        execution_mode="paper",
                        symbol="FAKE/USDT",
                        side="long",
                        quantity=1.0,
                        entry_price=1.0,
                        current_price=101.0,
                        leverage=1.0,
                        realized_pnl=100.0,
                        close_fill_pnl=100.0,
                        settlement_status="reconciled",
                        is_open=False,
                        okx_inst_id="FAKE-USDT-SWAP",
                        created_at=met_opened,
                        closed_at=met_closed,
                    ),
                    Order(
                        model_name="okx_authoritative_sync",
                        execution_mode="paper",
                        symbol="MET/USDT",
                        side="sell",
                        order_type="market",
                        quantity=3.0,
                        price=10.0,
                        status="filled",
                        fee=0.0,
                        exchange_order_id="met-entry",
                        filled_at=met_opened,
                        created_at=met_opened,
                        okx_inst_id="MET-USDT-SWAP",
                        okx_trade_ids="trade-met-entry",
                        okx_sync_status=OKX_SYNC_CONFIRMED,
                    ),
                    Order(
                        model_name="okx_authoritative_sync",
                        execution_mode="paper",
                        symbol="MET/USDT",
                        side="buy",
                        order_type="market",
                        quantity=3.0,
                        price=11.0,
                        status="filled",
                        fee=0.0,
                        exchange_order_id="met-close",
                        filled_at=met_closed,
                        created_at=met_closed,
                        okx_inst_id="MET-USDT-SWAP",
                        okx_trade_ids="trade-met-close",
                        okx_sync_status=OKX_SYNC_CONFIRMED,
                    ),
                ]
            )

        payload = await dashboard.get_daily_pnl_records(mode="paper", days=7)
    finally:
        await close_db()

    day = next(row for row in payload["records"] if row["date"] == "2026-07-05")
    assert day["trade_count"] == 2
    assert day["win_count"] == 1
    assert day["loss_count"] == 1
    assert day["realized_profit"] == pytest.approx(4.3971172)
    assert day["realized_loss"] == pytest.approx(3.3)
    assert day["realized_pnl"] == pytest.approx(1.0971172)
    assert day["daily_settled_profit"] == pytest.approx(4.3971172)
    assert day["daily_settled_loss"] == pytest.approx(-3.3)
    assert day["daily_settled_pnl"] == pytest.approx(1.0971172)
    assert day["daily_total_pnl"] == pytest.approx(1.0971172)
    assert day["cumulative_total_pnl"] == pytest.approx(1.0971172)
    assert day["symbols"] == ["MET/USDT", "PROS/USDT"]
    assert {item["symbol"] for item in day["position_details"]} == {"MET/USDT", "PROS/USDT"}
    assert all(item["symbol"] != "FAKE/USDT" for item in day["position_details"])


async def _async_value(value):
    return value


def test_dashboard_fallback_logger_redacts_exception_text(
    monkeypatch,
) -> None:
    leaked_value = "abcdefghijklmnopqrstuvwxyz123456"
    events: list[dict[str, Any]] = []

    class FakeLogger:
        def debug(self, event: str, **fields: Any) -> None:
            events.append({"event": event, **fields})

    monkeypatch.setattr(dashboard, "logger", FakeLogger())

    dashboard._log_dashboard_fallback(
        "unit fallback",
        RuntimeError(f"Authorization: Bearer {leaked_value} failed"),
        mode="paper",
    )

    assert events == [
        {
            "event": "unit fallback",
            "error": "Authorization: *** failed",
            "mode": "paper",
        }
    ]


def test_dashboard_execution_reason_uses_raw_llm_response_for_orm_decision() -> None:
    decision = SimpleNamespace(
        was_executed=False,
        action="long",
        confidence=0.9,
        feature_snapshot={"volume_ratio": 0.01},
        raw_llm_response={"entry_filters": {"min_entry_volume_ratio": 2.0}},
    )

    reason = dashboard._fallback_execution_reason_clean(decision)

    assert reason


def test_dashboard_exit_reason_prefers_raw_exchange_error_without_order() -> None:
    decision = SimpleNamespace(
        was_executed=False,
        action="close_long",
        confidence=0.9,
        reasoning="AI 建议平仓",
        feature_snapshot={},
        raw_llm_response={
            "execution_result": {
                "status": "rejected",
                "raw_response": {
                    "error": (
                        'okx {"code":"1","data":[{"ordId":"","sCode":"51028",'
                        '"sMsg":"Contract under delivery."}],"msg":"All operations failed"}'
                    )
                },
            }
        },
    )

    reason = dashboard._fallback_execution_reason_clean(decision)

    assert "OKX 51028" in reason
    assert "Contract under delivery" in reason
    assert "本地平仓委托记录" not in reason


def test_dashboard_exit_reason_recovers_from_generic_local_order_fallback() -> None:
    decision = SimpleNamespace(
        was_executed=False,
        action="close_short",
        confidence=0.9,
        reasoning="AI 建议平仓",
        feature_snapshot={},
        execution_reason=("这条平仓决策没有找到对应的本地平仓委托记录，因此系统未把它视为已执行。"),
        raw_llm_response={
            "untradable_exit_execution_error": {
                "reason": "okx {'sCode': '51028', 'sMsg': 'Contract under delivery.'}"
            }
        },
    )

    reason = dashboard._display_execution_reason(decision)

    assert "OKX 51028" in reason
    assert "本地平仓委托记录" not in reason


@pytest.mark.asyncio
async def test_dashboard_account_balance_is_mode_aware(monkeypatch) -> None:
    async def fake_okx_snapshot(mode: str) -> dict[str, Any]:
        assert mode == "live"
        return {"equity": 456.0, "total": 456.0, "free": 123.0}

    monkeypatch.setattr(dashboard, "_get_dashboard_okx_account_snapshot", fake_okx_snapshot)
    monkeypatch.setattr(dashboard.mode_manager, "_mode", TradingMode.LIVE)

    payload = await dashboard.get_account_balance()

    assert payload["mode"] == "live"
    assert payload["virtual_accounts"] == []
    assert payload["live_balance"] == 456.0
    assert payload["account_equity"] == 456.0
    assert payload["available_balance"] == 123.0
    assert payload["balance_source"] == "okx_authoritative"


def test_server_monitor_uses_probe_timeout_budget() -> None:
    service, ssh = _build_server_monitor_service()

    result = service.collect_sync()

    assert result["available"] is True
    assert ssh.closed is True
    assert ssh.exec_calls
    assert ssh.exec_calls[0]["timeout"] == SERVER_MONITOR_REMOTE_COMMAND_TIMEOUT_SECONDS
    assert ssh.exec_calls[0]["timeout"] > 12


def test_server_monitor_status_can_use_async_loaded_info_override() -> None:
    def unexpected_loader(_root: object) -> object:
        raise AssertionError("sync info loader should not run")

    service, ssh = _build_server_monitor_service(stdout='{"hostname": "model-host"}')
    service.info_loader = unexpected_loader

    result = service.get_status_sync(info_override=_FakeServerInfo())

    assert ssh.exec_calls
    assert result["available"] is True
    assert result["hostname"] == "model-host"


def test_server_monitor_defaults_to_model_server_info_loader() -> None:
    service = server_monitor_status.ServerMonitorStatusService(
        model_id_provider=lambda: "qwen3-32b-trade",
    )

    assert service.info_loader is server_monitor_status.load_model_server_info_for_monitor


def test_server_monitor_command_timeout_is_classified_and_redacted() -> None:
    leaked_value = "abcdefghijklmnopqrstuvwxyz123456"
    service, ssh = _build_server_monitor_service(
        raise_exc=TimeoutError(f"Authorization: Bearer {leaked_value} timed out"),
    )

    result = service.collect_sync()

    assert ssh.closed is True
    assert result["available"] is False
    assert result["status"] == "remote_command_timeout"
    assert leaked_value not in result["message"]
    assert "Authorization: ***" in result["message"]


def test_server_monitor_ssh_auth_failure_is_classified_without_leaking_secret() -> None:
    leaked_value = "abcdefghijklmnopqrstuvwxyz123456"

    def failing_connector(*_args: Any, **_kwargs: Any) -> Any:
        raise paramiko.AuthenticationException(f"Authentication failed {leaked_value}")

    service = server_monitor_status.ServerMonitorStatusService(
        model_id_provider=lambda: "qwen3-32b-trade",
        info_loader=lambda _root: _FakeServerInfo(),
        ssh_connector=failing_connector,
    )

    result = service.collect_sync()

    assert result["available"] is False
    assert result["remote_monitor_available"] is False
    assert result["status"] == "ssh_auth_failed"
    assert leaked_value not in result["message"]
    assert result["credential_source"]["host"] == "203.0.113.17"
    assert result["credential_source"]["password"] == "***"


def test_server_monitor_status_uses_short_cache() -> None:
    clock = [100.0]
    service, ssh = _build_server_monitor_service(
        stdout='{"hostname": "model-host"}',
        clock=lambda: clock[0],
    )

    first = service.get_status_sync()
    first["hostname"] = "mutated-by-caller"
    second = service.get_status_sync()

    assert ssh.exec_calls
    assert len(ssh.exec_calls) == 1
    assert second["hostname"] == "model-host"
    assert second["available"] is True
    assert second["cache"]["status"] == "fresh"


def test_server_monitor_status_cache_expires() -> None:
    clock = [200.0]
    service, ssh = _build_server_monitor_service(
        stdout='{"hostname": "model-host"}',
        clock=lambda: clock[0],
    )

    service.get_status_sync()
    clock[0] += service.cache_ttl_seconds + 0.1
    service.get_status_sync()

    assert len(ssh.exec_calls) == 2


def test_server_monitor_status_keeps_stale_cache_when_refresh_fails() -> None:
    clock = [250.0]
    service, good_ssh = _build_server_monitor_service(
        stdout='{"hostname": "model-host"}',
        clock=lambda: clock[0],
    )

    service.get_status_sync()
    clock[0] += service.cache_ttl_seconds + 0.1
    leaked_value = "abcdefghijklmnopqrstuvwxyz123456"
    bad_ssh = _FakeSSH()

    def failing_exec_remote_command(*args: Any, **kwargs: Any) -> SimpleNamespace:
        bad_ssh.exec_calls.append({"args": args, **kwargs})
        return SimpleNamespace(
            status=1,
            stdout="",
            stderr=f"Authorization: Bearer {leaked_value} failed",
        )

    service.ssh_connector = lambda *args, **kwargs: bad_ssh
    service.command_executor = failing_exec_remote_command

    result = service.get_status_sync()

    assert len(good_ssh.exec_calls) == 1
    assert len(bad_ssh.exec_calls) == 1
    assert result["available"] is True
    assert result["hostname"] == "model-host"
    assert result["cache"]["status"] == "stale_refresh_failed"
    assert result["refresh_error"]["status"] == "remote_command_failed"
    assert leaked_value not in result["refresh_error"]["message"]
    assert "Authorization: ***" in result["refresh_error"]["message"]


def test_server_monitor_status_returns_stale_cache_while_refreshing() -> None:
    clock = [300.0]
    service, ssh = _build_server_monitor_service(
        stdout='{"hostname": "model-host"}',
        clock=lambda: clock[0],
    )

    service.get_status_sync()
    clock[0] += service.cache_ttl_seconds + 0.1

    assert service._refresh_lock.acquire(blocking=False) is True
    try:
        result = service.get_status_sync()
    finally:
        service._refresh_lock.release()

    assert len(ssh.exec_calls) == 1
    assert result["hostname"] == "model-host"
    assert result["cache"]["status"] == "stale_refreshing"
    assert result["cache"]["age_seconds"] > service.cache_ttl_seconds


def test_server_monitor_status_returns_refreshing_without_cache() -> None:
    service, ssh = _build_server_monitor_service(stdout='{"hostname": "model-host"}')

    assert service._refresh_lock.acquire(blocking=False) is True
    try:
        result = service.get_status_sync()
    finally:
        service._refresh_lock.release()

    assert len(ssh.exec_calls) == 0
    assert result["available"] is False
    assert result["status"] == "server_monitor_refreshing"
    assert result["cache"]["status"] == "initial_refreshing"


def test_server_monitor_invalid_json_payload_is_not_reported_as_ssh_failed() -> None:
    leaked_value = "abcdefghijklmnopqrstuvwxyz123456"
    service, ssh = _build_server_monitor_service(
        stdout=f"boot log Authorization: Bearer {leaked_value}",
    )

    result = service.collect_sync()

    assert ssh.closed is True
    assert result["available"] is False
    assert result["status"] == "remote_payload_invalid"
    assert leaked_value not in result["message"]
    assert "Authorization: ***" in result["message"]


def test_server_monitor_non_object_json_payload_is_classified_without_exception() -> None:
    service, _ssh = _build_server_monitor_service(stdout="[]")

    result = service.collect_sync()

    assert result["available"] is False
    assert result["status"] == "remote_payload_invalid"
    assert "non-object JSON payload" in result["message"]


def test_server_monitor_remote_command_failure_is_redacted() -> None:
    leaked_value = "abcdefghijklmnopqrstuvwxyz123456"
    service, _ssh = _build_server_monitor_service(
        status=1,
        stdout='{"token": "stdout-secret-value"}',
        stderr=f"password=stderr-secret Authorization: Bearer {leaked_value}",
    )

    result = service.collect_sync()

    assert result["available"] is False
    assert result["status"] == "remote_command_failed"
    assert leaked_value not in result["message"]
    assert "stderr-secret" not in result["message"]
    assert "Authorization: ***" in result["message"]
    assert "password=***" in result["message"]


async def test_collect_platform_runtime_status_uses_lightweight_child_endpoint_contracts(
    monkeypatch,
) -> None:
    requests: list[tuple[str, str, str]] = []
    client_options: dict[str, Any] = {}

    fake_settings = SimpleNamespace(
        get_fixed_ai_models=lambda include_empty=False: [
            {
                "name": "main",
                "label": "主模型",
                "api_base": "http://llm.test/v1",
                "api_key": "hidden-llm-key",
                "model": "qwen3-14b-trade",
                "enabled": True,
            }
        ],
        local_ai_tools_api_base="http://local-ai.test",
        local_ai_tools_api_key="hidden-tools-key",
    )
    monkeypatch.setattr(server_monitor_status, "settings", fake_settings)

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args
            client_options.update(kwargs)

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
        ) -> httpx.Response:
            requests.append((method, url, str((headers or {}).get("Authorization") or "")))
            request = httpx.Request(method, url)
            if url == "http://llm.test/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "qwen3-14b-trade"}]},
                    request=request,
                )
            if url == "http://local-ai.test/health/live":
                return httpx.Response(
                    200,
                    json={
                        "service": "phase3_quant_api",
                        "trained_models_available": True,
                        "child_endpoints": {
                            "profit_prediction": {
                                "available": True,
                                "path": "/profit/predict",
                                "probe_mode": "metadata_contract",
                            },
                            "exit_advice": {
                                "available": False,
                                "path": "/exit/advise",
                                "probe_mode": "metadata_contract",
                            },
                        },
                    },
                    request=request,
                )
            if url == "http://local-ai.test/models/status":
                return httpx.Response(
                    200,
                    json={
                        "available": True,
                        "child_endpoints": {
                            "profit_prediction": {
                                "available": True,
                                "path": "/profit/predict",
                                "probe_mode": "metadata_contract",
                            },
                            "exit_advice": {
                                "available": False,
                                "path": "/exit/advise",
                                "probe_mode": "metadata_contract",
                            },
                        },
                    },
                    request=request,
                )
            raise AssertionError(f"unexpected heavy inference probe: {method} {url}")

    monkeypatch.setattr(server_monitor_status.httpx, "AsyncClient", FakeAsyncClient)

    result = await server_monitor_status.collect_platform_runtime_status()

    assert result["ai_models"][0]["available"] is True
    tools = result["local_ai_tools"]
    assert tools["available"] is True
    assert tools["health"]["ok"] is True
    assert tools["status"]["ok"] is True
    assert tools["model_bundle_available"] is True
    assert tools["child_endpoints"]["profit_prediction"]["available"] is True
    assert tools["child_endpoints"]["exit_advice"]["available"] is False
    assert tools["child_endpoints"]["profit_prediction"]["actual_inference_probe"] is False
    assert tools["health"]["probe_mode"] == "liveness"
    assert tools["status"]["probe_mode"] == "metadata_status"
    assert tools["expected_platform_api_base"] == "http://127.0.0.1:18001"
    assert tools["tunnel_contract"]["status"] == "external_or_dev_endpoint"
    assert any(url.endswith("/health/live") for _method, url, _auth in requests)
    assert any(url.endswith("/models/status") for _method, url, _auth in requests)
    assert all(method == "GET" for method, _url, _auth in requests)
    limits = client_options["limits"]
    assert limits.max_keepalive_connections == 0
    assert limits.max_connections == 4
    assert client_options["trust_env"] is False


async def test_collect_platform_runtime_status_falls_back_to_liveness_when_status_fails(
    monkeypatch,
) -> None:
    requests: list[str] = []
    fake_settings = SimpleNamespace(
        get_fixed_ai_models=lambda include_empty=False: [],
        local_ai_tools_api_base="http://local-ai.test",
        local_ai_tools_api_key="hidden-tools-key",
    )
    monkeypatch.setattr(server_monitor_status, "settings", fake_settings)

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
        ) -> httpx.Response:
            requests.append(url)
            request = httpx.Request(method, url)
            if url.endswith("/models/status"):
                return httpx.Response(503, json={"detail": "busy"}, request=request)
            if url.endswith("/health/live"):
                return httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "service": "phase3_quant_api",
                        "model_bundle_available": True,
                        "child_endpoints": {
                            "profit_prediction": {"available": True, "path": "/profit/predict"},
                        },
                    },
                    request=request,
                )
            raise AssertionError(f"unexpected request: {url}")

    monkeypatch.setattr(server_monitor_status.httpx, "AsyncClient", FakeAsyncClient)

    result = await server_monitor_status.collect_platform_runtime_status()

    tools = result["local_ai_tools"]
    assert set(requests) == {
        "http://local-ai.test/models/status",
        "http://local-ai.test/health/live",
    }
    assert tools["available"] is True
    assert tools["service_available"] is True
    assert tools["model_bundle_available"] is False
    assert tools["artifact_status"] == "unavailable"
    assert tools["child_metadata_ready_count"] == 0
    assert tools["child_endpoints"]["profit_prediction"]["available"] is False
    assert tools["health"]["probe_mode"] == "liveness"
    assert tools["status"]["probe_mode"] == "metadata_status"


async def test_collect_platform_runtime_status_does_not_resurrect_rejected_bundle(
    monkeypatch,
) -> None:
    fake_settings = SimpleNamespace(
        get_fixed_ai_models=lambda include_empty=False: [],
        local_ai_tools_api_base="http://local-ai.test",
        local_ai_tools_api_key="hidden-tools-key",
    )
    monkeypatch.setattr(server_monitor_status, "settings", fake_settings)

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
        ) -> httpx.Response:
            request = httpx.Request(method, url)
            if url.endswith("/models/status"):
                return httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "service": "phase3_quant_api",
                        "available": False,
                        "model_bundle_available": False,
                        "paper_trading_permission": True,
                        "child_endpoints": {
                            "profit_prediction": {
                                "available": False,
                                "path": "/profit/predict",
                            }
                        },
                    },
                    request=request,
                )
            if url.endswith("/health/live"):
                return httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "service": "phase3_quant_api",
                        "model_bundle_available": True,
                        "child_endpoints": {
                            "profit_prediction": {
                                "available": True,
                                "path": "/profit/predict",
                            }
                        },
                    },
                    request=request,
                )
            raise AssertionError(f"unexpected request: {url}")

    monkeypatch.setattr(server_monitor_status.httpx, "AsyncClient", FakeAsyncClient)

    result = await server_monitor_status.collect_platform_runtime_status()
    tools = result["local_ai_tools"]

    assert tools["model_bundle_available"] is False
    assert tools["paper_trading_permission"] is False
    assert tools["permission_status"] == "shadow"
    assert tools["paper_trading_blockers"] == ["model_bundle_unavailable"]
    assert tools["artifact_status"] == "unavailable"
    assert tools["child_endpoints"]["profit_prediction"]["available"] is False
    assert tools["child_contract_status"] == "artifact_unavailable"


async def test_collect_platform_runtime_status_blocks_paper_permission_when_children_are_missing(
    monkeypatch,
) -> None:
    fake_settings = SimpleNamespace(
        get_fixed_ai_models=lambda include_empty=False: [],
        local_ai_tools_api_base="http://local-ai.test",
        local_ai_tools_api_key="hidden-tools-key",
    )
    monkeypatch.setattr(server_monitor_status, "settings", fake_settings)

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
        ) -> httpx.Response:
            request = httpx.Request(method, url)
            if url.endswith("/models/status"):
                return httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "service": "phase3_quant_api",
                        "available": True,
                        "model_bundle_available": True,
                        "paper_trading_permission": True,
                        "live_trading_permission": True,
                    },
                    request=request,
                )
            if url.endswith("/health/live"):
                return httpx.Response(
                    200,
                    json={"ok": True, "service": "phase3_quant_api"},
                    request=request,
                )
            raise AssertionError(f"unexpected request: {url}")

    monkeypatch.setattr(server_monitor_status.httpx, "AsyncClient", FakeAsyncClient)

    result = await server_monitor_status.collect_platform_runtime_status()
    tools = result["local_ai_tools"]

    assert tools["model_bundle_available"] is True
    assert tools["child_metadata_ready_count"] == 0
    assert tools["paper_trading_permission"] is False
    assert tools["live_trading_permission"] is False
    assert tools["permission_status"] == "shadow"
    assert tools["paper_trading_blockers"] == ["phase3_quant_child_endpoints_not_ready"]


async def test_collect_platform_runtime_status_uses_env_local_tools_key_when_settings_empty(
    monkeypatch,
) -> None:
    requests: list[tuple[str, str, str]] = []

    fake_settings = SimpleNamespace(
        get_fixed_ai_models=lambda include_empty=False: [],
        local_ai_tools_api_base="http://local-ai.test",
        local_ai_tools_api_key="",
    )
    monkeypatch.setattr(server_monitor_status, "settings", fake_settings)
    monkeypatch.setenv("LOCAL_AI_TOOLS_API_KEY", "env-tools-key")

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
        ) -> httpx.Response:
            requests.append((method, url, str((headers or {}).get("Authorization") or "")))
            payload = {"available": True}
            if url.endswith("/health/live"):
                payload = {
                    "available": True,
                    "service": "phase3_quant_api",
                    "child_endpoints": {
                        "profit_prediction": {
                            "available": True,
                            "path": "/profit/predict",
                        }
                    },
                }
            return httpx.Response(200, json=payload, request=httpx.Request(method, url))

    monkeypatch.setattr(server_monitor_status.httpx, "AsyncClient", FakeAsyncClient)

    result = await server_monitor_status.collect_platform_runtime_status()

    assert result["local_ai_tools"]["available"] is True
    assert ("GET", "http://local-ai.test/models/status", "Bearer env-tools-key") in requests
    assert ("GET", "http://local-ai.test/health/live", "Bearer env-tools-key") in requests
    assert all(method == "GET" for method, _url, _auth in requests)


async def test_collect_platform_runtime_status_defaults_to_phase3_tunnel_when_unconfigured(
    monkeypatch,
) -> None:
    requests: list[tuple[str, str]] = []

    fake_settings = SimpleNamespace(
        get_fixed_ai_models=lambda include_empty=False: [
            {
                "name": "decision_maker",
                "role": "decision_maker",
                "api_base": "http://127.0.0.1:18000/v1",
                "api_key": "",
                "model": "qwen3.8-27b",
                "enabled": True,
            }
        ],
        local_ai_tools_api_base="",
        local_ai_tools_api_key="",
    )
    monkeypatch.setattr(server_monitor_status, "settings", fake_settings)

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
        ) -> httpx.Response:
            requests.append((method, url))
            request = httpx.Request(method, url)
            if url == "http://127.0.0.1:18000/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "qwen3.8-27b"}]},
                    request=request,
                )
            if url == "http://127.0.0.1:18002/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "deepseek-r1-14b-risk"}]},
                    request=request,
                )
            if url == "http://127.0.0.1:18003/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "BB-FinQuant-Expert-14B"}]},
                    request=request,
                )
            if url == "http://127.0.0.1:18001/health/live":
                return httpx.Response(
                    200,
                    json={"ok": True, "service": "phase3_quant_api", "root": "/data/BB"},
                    request=request,
                )
            if url == "http://127.0.0.1:18001/models/status":
                return httpx.Response(200, json={"available": True}, request=request)
            return httpx.Response(200, json={"available": True}, request=request)

    monkeypatch.setattr(server_monitor_status.httpx, "AsyncClient", FakeAsyncClient)

    result = await server_monitor_status.collect_platform_runtime_status()

    tools = result["local_ai_tools"]
    assert tools["available"] is True
    assert tools["configured"] is False
    assert tools["using_default_phase3_tunnel"] is True
    assert tools["api_base"] == "http://127.0.0.1:18001"
    assert tools["configured_api_base"] == ""
    assert ("GET", "http://127.0.0.1:18001/health/live") in requests
    assert ("GET", "http://127.0.0.1:18001/models/status") in requests
    tunnels = result["model_tunnels"]
    assert result["topology_profile"] == "target_single_model"
    assert tunnels["ready"] is True
    assert tunnels["can_call_expert"] is True
    assert tunnels["can_call_quant_tool"] is True
    assert tunnels["can_create_strategy"] is True
    assert tunnels["unavailable_ports"] == []


async def test_collect_platform_runtime_status_flags_wrong_local_ai_loopback_port(
    monkeypatch,
) -> None:
    fake_settings = SimpleNamespace(
        get_fixed_ai_models=lambda include_empty=False: [],
        local_ai_tools_api_base="http://127.0.0.1:8001",
        local_ai_tools_api_key="hidden-tools-key",
    )
    monkeypatch.setattr(server_monitor_status, "settings", fake_settings)

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
        ) -> httpx.Response:
            request = httpx.Request(method, url)
            return httpx.Response(200, json={"available": True}, request=request)

    monkeypatch.setattr(server_monitor_status.httpx, "AsyncClient", FakeAsyncClient)

    result = await server_monitor_status.collect_platform_runtime_status()

    tools = result["local_ai_tools"]
    assert tools["available"] is False
    assert tools["tunnel_contract"]["status"] == "wrong_loopback_port"
    assert tools["tunnel_contract"]["expected"] == "http://127.0.0.1:18001"
    assert "18001" in tools["config_issue"]
    tunnels = result["model_tunnels"]
    assert tunnels["can_call_quant_tool"] is False
    assert tunnels["can_create_strategy"] is False
    assert 18001 in tunnels["unavailable_ports"]
    quant_tunnel = next(row for row in tunnels["tunnels"] if row["local_port"] == 18001)
    assert quant_tunnel["available"] is False
    assert quant_tunnel["status"] != "ok"


async def test_collect_platform_runtime_status_rejects_external_decision_route(
    monkeypatch,
) -> None:
    fake_settings = SimpleNamespace(
        get_fixed_ai_models=lambda include_empty=False: [
            {
                "name": "decision_maker",
                "label": "最终交易员",
                "api_base": "https://api.deepseek.com/v1",
                "api_key": "hidden-deepseek-key",
                "model": "deepseek-v4-pro",
                "enabled": True,
            },
            {
                "name": "trend_expert",
                "label": "趋势专家",
                "api_base": "http://127.0.0.1:18003/v1",
                "api_key": "",
                "model": "BB-FinQuant-Expert-14B",
                "enabled": True,
            },
        ],
        local_ai_tools_api_base="http://127.0.0.1:18001",
        local_ai_tools_api_key="hidden-tools-key",
        high_risk_review_api_base="http://127.0.0.1:18002/v1",
        high_risk_review_api_key="",
        high_risk_review_model="deepseek-r1-14b-risk",
    )
    monkeypatch.setattr(server_monitor_status, "settings", fake_settings)

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
        ) -> httpx.Response:
            request = httpx.Request(method, url)
            if url == "https://api.deepseek.com/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "deepseek-v4-pro"}]},
                    request=request,
                )
            if url == "http://127.0.0.1:18003/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "BB-FinQuant-Expert-14B"}]},
                    request=request,
                )
            if url == "http://127.0.0.1:18002/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "deepseek-r1-14b-risk"}]},
                    request=request,
                )
            if url == "http://127.0.0.1:18001/health/live":
                return httpx.Response(
                    200,
                    json={"ok": True, "service": "phase3_quant_api", "root": "/data/BB"},
                    request=request,
                )
            if url == "http://127.0.0.1:18001/models/status":
                return httpx.Response(200, json={"available": True}, request=request)
            return httpx.Response(200, json={"available": True}, request=request)

    monkeypatch.setattr(server_monitor_status.httpx, "AsyncClient", FakeAsyncClient)

    result = await server_monitor_status.collect_platform_runtime_status()

    runtime = server_monitor_status._platform_runtime_to_model_runtime(result)
    assert runtime["vllm"]["name"] == "decision_maker"
    assert runtime["vllm"]["provider_model"] == "deepseek-v4-pro"
    tunnels = result["model_tunnels"]
    assert tunnels["decision_route"]["external"] is True
    assert tunnels["decision_route"]["available"] is True
    assert tunnels["can_call_decision_maker"] is False
    assert tunnels["can_create_strategy"] is False
    assert 18000 in tunnels["unavailable_ports"]
    qwen_tunnel = next(row for row in tunnels["tunnels"] if row["local_port"] == 18000)
    assert qwen_tunnel["required"] is True
    assert qwen_tunnel["status"] == "invalid_external_route"


async def test_symbols_available_error_response_is_redacted(
    monkeypatch,
) -> None:
    leaked_value = "abcdefghijklmnopqrstuvwxyz123456"

    async def failing_sdk_symbols() -> list[str]:
        raise RuntimeError("SDK unavailable")

    class FakeDataService:
        async def get_available_symbols(self) -> list[str]:
            raise RuntimeError(f"Authorization: Bearer {leaked_value} failed")

    monkeypatch.setitem(
        sys.modules,
        "data_feed.okx_sdk_client",
        SimpleNamespace(get_available_symbols=failing_sdk_symbols),
    )
    monkeypatch.setattr(dashboard, "_data_service", FakeDataService())

    result = await symbols.get_available_symbols()

    assert result["count"] == 0
    assert result["symbols"] == []
    assert leaked_value not in result["error"]
    assert result["error"] == "Authorization: *** failed"
