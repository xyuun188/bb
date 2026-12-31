"""Regression coverage for the split dashboard with trading stopped."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from config.settings import settings
from db.session import close_db, init_db
from services import okx_position_history_store, server_monitor_status
from web_dashboard.api import dashboard, system_audit


@pytest.fixture
def paper_only(monkeypatch):
    manager = SimpleNamespace(mode=SimpleNamespace(value="paper"))
    monkeypatch.setattr(system_audit, "mode_manager", manager)
    monkeypatch.setattr(dashboard, "mode_manager", manager)
    monkeypatch.setattr(dashboard, "_dashboard_okx_executor_for_mode", lambda mode: None)
    monkeypatch.setattr(system_audit, "_cached_okx_authoritative_sync_summary", lambda: None)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [TimeoutError(), None, [{"bad": True}]])
async def test_unverified_positions_are_not_zero(monkeypatch, paper_only, outcome):
    fetch = AsyncMock(return_value=outcome)
    if isinstance(outcome, Exception):
        fetch.side_effect = outcome
    monkeypatch.setattr(dashboard, "_fetch_dashboard_okx_positions_uncached", fetch)
    card = await system_audit._position_price_integrity_audit()
    fetch.assert_awaited_once_with("paper", executor=None)
    assert card["status"] == "warning"
    assert card["details"]["checked_modes"] == []
    assert card["details"]["local_open_positions"] is None
    assert card["details"]["exchange_open_positions"] is None
    assert card["details"]["root_cause_summary"]["status"] == "incomplete"


@pytest.mark.asyncio
@pytest.mark.parametrize("open_count", [0, 1])
async def test_standalone_audit_reads_paper_without_opening_live(
    monkeypatch, tmp_path, paper_only, open_count
):
    await close_db()
    monkeypatch.setattr(
        settings, "database_url", f"sqlite+aiosqlite:///{(tmp_path / 'audit.db').as_posix()}"
    )
    await init_db()
    position = {
        "symbol": "USDC/USDT:USDT",
        "side": "long",
        "contracts": 2,
        "markPrice": 0.99,
        "entryPrice": 1.0,
        "info": {
            "instId": "USDC-USDT-SWAP",
            "pos": "2",
            "ctVal": "10",
            "avgPx": "1",
            "markPx": "0.99",
        },
    }
    client = SimpleNamespace(get_positions_strict=AsyncMock(return_value=[position] * open_count))
    factory = AsyncMock(return_value=client)
    monkeypatch.setattr(dashboard, "_dashboard_read_only_okx_executor", factory)
    try:
        card = await system_audit._position_price_integrity_audit()
    finally:
        await close_db()
    factory.assert_awaited_once_with("paper")
    assert card["status"] == ("ok" if not open_count else "critical")
    assert card["details"]["checked_modes"] == ["paper"]
    assert card["details"]["exchange_open_positions"] == open_count
    assert card["details"]["local_open_positions"] == 0
    assert card["details"]["live_repair_mutation"] is False


@pytest.mark.asyncio
async def test_no_fills_are_not_advertised_as_verified(monkeypatch):
    monkeypatch.setattr(
        system_audit,
        "_load_trade_execution_contract_report",
        AsyncMock(return_value={"summary": {"executed_entry_count": 0, "executed_exit_count": 0}}),
    )
    card = await system_audit._trade_execution_contract_audit()
    assert "无法验证" in card["summary"]


@pytest.mark.asyncio
async def test_maintenance_retries_after_failure_without_browser(monkeypatch, paper_only):
    monkeypatch.setattr(settings, "database_url", "postgresql+asyncpg://runtime")
    sleep = AsyncMock(side_effect=[None, None, asyncio.CancelledError()])
    monkeypatch.setattr(dashboard.asyncio, "sleep", sleep)
    get = AsyncMock(side_effect=[TimeoutError(), {}])
    monkeypatch.setattr(dashboard, "get_daily_pnl_records", get)
    monkeypatch.setattr(
        dashboard, "_refresh_recent_paper_closes", AsyncMock(side_effect=TimeoutError())
    )
    with pytest.raises(asyncio.CancelledError):
        await dashboard.maintain_dashboard_daily_pnl()
    assert get.await_count == 2
    get.assert_awaited_with(mode="paper", days=30)
    assert all(call.args[0] > 0 for call in sleep.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("age,expected", [(180, 1), (1, 0)])
async def test_default_snapshot_does_not_stamp_an_expired_ledger_as_fresh(
    monkeypatch, age, expected
):
    key = dashboard._dashboard_closed_ledger_cache_key(
        "paper", dashboard.EXECUTION_LEDGER_MODEL_NAMES
    )
    monkeypatch.setattr(
        dashboard, "_dashboard_heavy_cache", {key: (datetime.now(UTC) - timedelta(seconds=age), {})}
    )
    monkeypatch.setattr(dashboard, "_dashboard_closed_ledger_refresh_tasks", {})
    monkeypatch.setattr(
        okx_position_history_store, "load_okx_position_history_watermark", lambda mode: None
    )
    rebuild = AsyncMock()
    monkeypatch.setattr(dashboard, "_rebuild_dashboard_closed_ledger_cache", rebuild)
    await dashboard._ensure_dashboard_daily_pnl_ledger_current("paper")
    assert rebuild.await_count == expected


@pytest.mark.parametrize("recovered", [True, False])
def test_service_probe_retries_but_never_fabricates_inactivity(monkeypatch, recovered):
    monkeypatch.setattr(server_monitor_status, "sys", SimpleNamespace(platform="linux"))
    timeout = (124, "", "timed out")
    result = (0, "MainPID=0\nLoadState=loaded\nActiveState=inactive", "")
    run = Mock(side_effect=[timeout, result if recovered else timeout])
    monkeypatch.setattr(server_monitor_status, "_safe_run_platform_command", run)
    row = server_monitor_status._platform_service_status("bb-paper-trading.service")
    assert run.call_count == 2
    assert row["active"] is (False if recovered else None)
    assert row["status"] == ("inactive" if recovered else "unknown")


@pytest.mark.asyncio
@pytest.mark.parametrize("category", ["network_error", "auth_error", "ok"])
async def test_model_route_only_retries_network_errors(monkeypatch, category):
    first = {"status_category": category, "data": {"data": []}}
    second = {"status_category": "ok", "data": {"data": [{"id": "qwen3.8-27b"}]}}
    probe = AsyncMock(side_effect=[first, second])
    monkeypatch.setattr(server_monitor_status, "_probe_platform_json", probe)
    client = object()
    result = await server_monitor_status._probe_model_route(client, "http://localhost/v1", "")
    if category == "network_error":
        probe.assert_awaited_with(
            client, "http://localhost/v1/models", api_key="", timeout_seconds=1.5
        )
        assert probe.await_count == 2 and result == second
    else:
        assert probe.await_count == 1 and result == first


def _settlement(pos_id, pnl):
    now = datetime.now(UTC)
    return {
        "instId": "ADA-USDT-SWAP",
        "posId": pos_id,
        "posSide": "net",
        "type": "2",
        "cTime": str(int((now - timedelta(hours=2)).timestamp() * 1000)),
        "uTime": str(int((now - timedelta(hours=1)).timestamp() * 1000)),
        "realizedPnl": pnl,
        "fee": "-0.5",
        "openMaxPos": "5",
        "closeTotalPos": "5",
        "openAvgPx": "1",
        "closeAvgPx": "0.9",
    }


def test_paper_closes_require_overlap_and_do_not_train_or_double_count(monkeypatch):
    known = _settlement("100", "2.0")
    missing = _settlement("101", "-2.25")
    mirror = [known]
    monkeypatch.setattr(dashboard, "_recent_paper_closes", [missing])
    assert dashboard._supplement_paper_closes(mirror) is mirror
    dashboard._recent_paper_closes.extend(
        [
            known,
            missing.copy(),
            _settlement("102", "NaN"),
            _settlement("103", None),
            dict(_settlement("104", "4"), type="1"),
            _settlement("", "6"),
        ]
    )
    rows = dashboard._supplement_paper_closes(mirror)
    assert len(rows) == 2 and len(mirror) == 1
    groups = dashboard._dashboard_position_history_official_rows_as_groups(rows, [], mode="paper")
    assert sum(g["realized_pnl"] for g in groups) == -0.25
    item = next(g for g in groups if g["okx_pos_id"] == "101")
    assert not item["trainable"] and "pending_local_settlement_mirror" in item["evidence_gaps"]
    mirror.append(missing)
    assert dashboard._supplement_paper_closes(mirror) is mirror


@pytest.mark.asyncio
async def test_read_only_history_retains_last_good_batch_on_failure(monkeypatch):
    from services.okx_native_facts import OkxNativeFactsClient

    rows = [_settlement("200", "0")]
    monkeypatch.setattr(dashboard, "_recent_paper_closes", [])
    monkeypatch.setattr(dashboard, "_dashboard_heavy_cache", {})
    monkeypatch.setattr(
        dashboard, "_dashboard_read_only_okx_executor", AsyncMock(return_value=object())
    )
    fetch = AsyncMock(side_effect=[rows, [], TimeoutError()])
    monkeypatch.setattr(OkxNativeFactsClient, "fetch_position_history_rows", fetch)
    await dashboard._refresh_recent_paper_closes()
    await dashboard._refresh_recent_paper_closes()
    with pytest.raises(TimeoutError):
        await dashboard._refresh_recent_paper_closes()
    assert dashboard._recent_paper_closes == rows
