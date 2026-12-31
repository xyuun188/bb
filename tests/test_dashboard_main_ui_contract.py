from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from web_dashboard.api import dashboard

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _u(escaped: str) -> str:
    return escaped.encode("ascii").decode("unicode_escape")


def test_dashboard_deduplicates_identical_inflight_reads() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "const inflightJSONRequests = new Map();" in script
    assert "const existingEntry = inflightJSONRequests.get(requestKey);" in script
    assert "if (existingEntry) return existingEntry.promise;" in script
    assert "const entry = { promise: request, controller };" in script
    assert "inflightJSONRequests.delete(requestKey);" in script


def test_dashboard_json_reader_reports_empty_or_truncated_success_responses() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    fetch_json = script.split("async function fetchJSON(url)", 1)[1].split(
        "function cancelInflightJSONRequest", 1
    )[0]

    assert "const responseText = await res.text();" in fetch_json
    assert "data = JSON.parse(responseText);" in fetch_json
    assert "服务返回空响应，未收到 JSON 数据" in fetch_json
    assert "服务返回了无效或不完整的 JSON 数据" in fetch_json
    assert "const data = res.status === 401" not in fetch_json


def test_dashboard_pagination_uses_delegated_latest_request_controls() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "function initPaginationControls()" in script
    assert "data-pagination-callback" in script
    assert "const PAGINATION_HANDLERS" in script
    assert "async function fetchLatestPageJSON(requestKey, url)" in script
    assert "paginatedRequestVersions.get(key) === version ? data : null" in script
    assert 'onclick="${callback}' not in script


def test_dashboard_background_polling_only_refreshes_visible_active_pages() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "if (!document.hidden && isPageActive('dashboard')) fetchPnlHistory();" in script
    assert "if (!document.hidden && isPageActive('dashboard')) fetchRecentDecisions();" in script
    assert "if (!document.hidden && isPageActive('trades')) fetchTrades();" in script


def test_opening_funnel_labels_observation_only_separately_from_executable_entries() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")

    assert "可执行开仓信号" in script
    assert "仅观察信号" in script
    assert "不会下单" in script
    assert "pre_order_facts: '交易前事实'" in script
    assert "shadow_training: '训练影子信号'" in script
    assert "历史费后质量门禁禁止下单" in script
    assert "只统计可执行但未成交的信号" in html


def test_analysis_list_omits_heavy_ml_payload_unless_requested() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    source = (PROJECT_ROOT / "web_dashboard/api/dashboard.py").read_text(encoding="utf-8")

    assert "include_ml_summary: bool = False" in source
    assert "if include_ml_summary and not include_detail" in source
    assert "include_ml_summary=true" in script
    assert "include_detail', 'false'" in script or "params.set('include_detail', 'false')" in script


def test_main_dashboard_removes_manual_symbol_selector() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert "\u6301\u4ed3\u5b9e\u65f6\u884c\u60c5" in html
    assert "\u4fdd\u8bc1\u91d1\u5360\u6bd4" in html
    assert (
        "\u4e0b\u5355\u4fdd\u8bc1\u91d1\u5360\u5f53\u524d\u6267\u884c\u8d26\u6237\u53ef\u7528\u4f59\u989d"
        in html
    )
    assert "+ \u5e01\u79cd" not in html
    assert "price-chart-symbol" not in html
    assert "price-chart-timeframe" not in html
    assert "populatePriceChartSymbols" not in script
    assert "onPriceChartSymbolChange" not in script
    assert "symbol-selector" not in html
    assert "symbol-dropdown" not in html
    assert "fetchActiveSymbols" not in script
    assert "fetchAvailableSymbols" not in script
    assert "/api/symbols/add" not in script
    assert "/api/symbols/remove" not in script
    assert "symbol-dropdown" not in style


def test_execution_account_settings_no_allocated_balance_control() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "exec-paper-allocated-balance" not in html
    assert "exec-live-allocated-balance" not in html
    assert "\u5206\u914d\u8d44\u91d1 USDT" not in html
    assert "body.allocated_balance" not in script
    assert "readNumberInput(`exec-${mode}-allocated-balance`)" not in script
    assert "账户权益和组合敞口连续生成" in html


def test_execution_account_ui_uses_okx_equity_pnl_not_local_trade_fallback() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "account.today_total_pnl ?? account.today_equity_pnl" not in script
    assert "const todayTotalPnl = valueNumber(account.today_equity_pnl);" in script
    assert "account.cumulative_total_pnl ?? account.total_pnl" not in script
    assert "const phase3TotalPnl = valueNumber(account.phase3_equity_pnl);" in script
    assert "今日OKX权益变化" in script
    assert "phase3EquityLabel" in script
    assert "phase3_equity_series_complete" in script
    assert "phase3_equity_observed_start_date" in script
    assert "entry_filled_order_count" in script
    assert "pending_settlement_close_count" in script


def test_unavailable_position_snapshot_overrides_cached_position_count_and_pnl() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "const positionsReadUnavailable = account.positions_read_unavailable === true;" in script
    assert "const openPositionCount = positionsReadUnavailable" in script
    assert "const unrealizedPnl = positionsReadUnavailable" in script
    assert "const rawOpenPositionCount = valueNumber(account.open_positions);" in script


def test_pnl_views_use_shared_trading_totals_and_refresh_while_visible() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")

    assert "valueNumber(account.today_trade_total_pnl)" in script
    assert "valueNumber(account.cumulative_trade_total_pnl)" in script
    assert "今日交易总盈亏" in script
    assert "累计交易总盈亏" in script
    assert "trade_pnl_start_date" in script
    assert "isPageActive('daily-pnl')" in script
    assert "fetchDailyPnlRecords({ silent: true })" in script
    assert "pnl-ledger=20261016" in html


def test_history_and_daily_pnl_pages_recover_from_slow_or_failed_reads() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")

    assert 'id="page-position-history"' in html
    assert 'id="page-daily-pnl"' in html
    assert "function schedulePageReadRetry(key, callback, delayMs = 3000)" in script
    assert "data?.status === 'warming'" in script
    assert "data.freshness?.is_stale" in script
    assert "schedulePageReadRetry('daily-pnl'" in script
    assert "schedulePageReadRetry('position-history'" in script
    assert "每日盈亏加载失败：" in script
    assert "历史持仓加载失败：" in script
    assert "escHtml(message)" in script


def test_daily_pnl_table_uses_plain_language_metrics() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    labels = (
        "今日已结算盈利",
        "今日已结算亏损",
        "今日未结算盈亏",
        "今日总盈亏",
        "累计总盈亏",
    )
    for label in labels:
        assert f"<th>{label}</th>" in html
        assert label in script
    assert [html.index(f"<th>{label}</th>") for label in labels] == sorted(
        html.index(f"<th>{label}</th>") for label in labels
    )
    assert "<th>当日已结算盈亏</th>" not in html
    assert "<th>OKX权益变化</th>" not in html
    assert "function dailyPnlUnsettledDisplay(row)" in script
    assert "function dailyPnlSettledProfitValue(row)" in script
    assert "function dailyPnlSettledLossValue(row)" in script
    assert "function dailyPnlValueDisplay(row, field, fallbackField = null)" in script
    assert "function dailyPnlEquityDisplay" not in script
    assert "今日总盈亏 = 今日已结算盈利 + 今日已结算亏损 + 今日未结算盈亏" in html
    assert '<td colspan="8"' in script
    assert "daily-pnl-split-v2" in html


def test_ai_model_settings_recognize_keyless_loopback_configuration() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "const configured = m.configured === true || Boolean(m.api_key);" in script
    assert "m.configuration_type === 'keyless_loopback'" in script


def test_market_analysis_distinguishes_observed_direction_from_open_permission() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")

    assert "function analysisDisplayAction(action, record = null)" in script
    assert "record.was_executed !== false" in script
    assert "zeroPositionSize || Boolean(record.execution_reason) ? 'hold' : value" in script
    assert "观望（看多观察）" in script
    assert "观望（看空观察）" in script
    assert "dashboard.js?v=20261029-model-permission-v3" in html
    assert "本地 ML 模型资格" in script
    assert "实盘候选权限" in script


def test_opening_funnel_explains_zero_entry_window_in_plain_language() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "本窗口没有形成可执行的做多或做空信号" in script
    assert "系统未提交新开仓订单" in script
    assert "entry_funnel_reasons" in script


def test_dashboard_refreshes_auth_status_in_topbar() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "fetchDashboardAuthStatus();" in script
    assert "setInterval(fetchDashboardAuthStatus, 60000);" in script
    assert "fetchJSON('/api/auth/status')" in script
    assert "dashboard-current-user" in script
    assert "logoutDashboard" in script
    assert "redirectToLogin('已退出登录。')" in script


def test_dashboard_refreshes_active_local_ml_status() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "if (isPageActive('ml-signal'))" in script
    assert "fetchMLSignalDashboard();" in script


def test_dashboard_distinguishes_ml_status_refresh_from_model_unavailable() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "const statusRefreshing = status.refresh_in_background === true" in script
    assert "statusCode === 'status_timeout'" in script
    assert "statusCode === 'request_error'" in script
    assert "const statusDisplay = statusRefreshing" in script
    assert "'状态刷新中'" in script
    assert "模型状态读取较慢，系统正在后台重试。" in script
    assert "暂时无法取得模型状态，系统正在自动重试。" in script


def test_dashboard_local_ai_tools_distinguishes_transport_from_model_readiness() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "const modelBundleAvailable = status.model_bundle_available === true;" in script
    assert "const paperTradingPermission = modelBundleAvailable" in script
    assert "&& status.paper_trading_permission === true;" in script
    assert "value: serviceAvailable" in script
    assert "'模型已就绪' : '服务已连接'" in script
    assert "训练模型产物未就绪；子接口不可用于模型交易" in script
    assert "'仅分析/采样'" in script
    assert "实际交易还需纸盘运行与逐笔门禁通过" in script


def test_strategy_learning_distinguishes_stale_snapshot_from_request_failure() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    view = (PROJECT_ROOT / "web_dashboard/static/js/strategy_learning_view.js").read_text(
        encoding="utf-8"
    )

    assert r"\u7b56\u7565\u8c03\u5ea6\u6682\u65f6\u65e0\u6cd5\u5237\u65b0" in script
    assert "当前显示最近一次有效快照" in view
    assert "这不代表策略服务已停止" in view


def test_trade_reflections_distinguish_pending_settlement_from_missing_evidence() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert "const authorityStatus = r.authority_status || {};" in script
    assert "本地暂存 ${signedMoney(fallbackPnl)} USDT，不能代替交易所结果" in script
    assert "authorityStatus.label || '等待交易所结算'" in script
    assert "dashboardReasonText(item)" in script
    assert "权威成交 outcome 缺失" not in script
    assert 'class="trade-reflection-pnl"' in script
    assert 'style="color:${pnlColor};white-space:nowrap;"' not in script
    assert ".trade-reflection-pnl" in style
    assert "min-width: 1660px;" in style
    assert "word-break: break-word;" in style


def test_trade_reflection_copy_is_localized_for_humans() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert "function reflectionTextPresentation(" in script
    assert "交易所已确认" in script
    assert "扣除手续费、计入资金费后" in script
    assert "把这笔结果加入训练对比" in script
    assert "不会只凭这一笔交易决定以后只做多或只做空" in script
    assert "等 OKX 返回完整的开仓、持仓、平仓和资金费记录" in script
    assert "${escHtml(r.mistake_summary || '-')}" not in script
    assert "${escHtml(r.improvement_summary || '-')}" not in script
    assert ".trade-reflection-copy" in style
    assert "overflow-wrap: anywhere;" in style


def test_expert_memory_table_uses_readable_structured_outcomes() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")
    source = (PROJECT_ROOT / "web_dashboard/api/dashboard.py").read_text(encoding="utf-8")

    assert 'class="expert-memory-table"' in html
    assert "<th>标的与方向</th>" in html
    assert "<th>结算结果</th>" in html
    assert "<th>经验结论</th>" in html
    assert "dashboard.js?v=20261029-model-permission-v3" in html
    assert "function expertMemoryPresentation(memory = {})" in script
    assert "function expertMemoryOutcome(memory = {})" in script
    assert "观察并复核分布" in script
    assert "计入资金费并扣除交易成本" in script
    assert "${escHtml(m.market_pattern || '-')}" not in script
    assert "${escHtml(m.lesson || '-')}" not in script
    assert '"realized_net_pnl_usdt"' in source
    assert '"net_return_after_all_cost_pct"' in source
    assert ".expert-memory-table" in style
    assert "min-width: 980px;" in style
    assert "@media (max-width: 1400px)" in style
    assert "overflow-wrap: anywhere;" in style


def test_dashboard_static_assets_keep_utf8_chinese_text() -> None:
    assets = [
        PROJECT_ROOT / "web_dashboard/static/index.html",
        PROJECT_ROOT / "web_dashboard/static/js/dashboard.js",
        PROJECT_ROOT / "web_dashboard/static/js/strategy_learning_view.js",
        PROJECT_ROOT / "web_dashboard/static/css/dashboard.css",
        PROJECT_ROOT / "web_dashboard/static/css/strategy_learning.css",
        PROJECT_ROOT / "web_dashboard/app.py",
    ]
    mojibake_markers = (
        "????",
        _u("\\u9427\\u8bf2\\u7d8d"),
        _u("\\u7039\\u70b5\\u6d0f"),
        _u("\\u9352\\u56e8\\u5d32"),
        _u("\\u5bb8\\u53c9\\u6e41"),
        _u("\\u7490\\ufe3d\\u57db"),
        _u("\\u6fb6\\u8fab\\u89e6"),
        _u("\\u68f0\\u52ec\\u6e61"),
        _u("\\u93c0\\u5241\\u6ced"),
        _u("\\u947b\\u5d89\\u5e9c"),
        _u("\\u942a\\u5b2b\\u6f98"),
        _u("\\u7ed4\\ue21a\\u5f5b"),
        _u("\\ufffd"),
    )

    for asset in assets:
        text = asset.read_text(encoding="utf-8")
        assert not any(marker in text for marker in mojibake_markers), asset


@pytest.mark.asyncio
@pytest.mark.parametrize(("flag", "age"), [(True, 864000), (False, 1)])
async def test_stopped_runtime_does_not_reuse_last_round(
    monkeypatch: pytest.MonkeyPatch, flag: bool, age: int
) -> None:
    snapshot = {
        "running": flag,
        "heartbeat_age_seconds": age,
        "started_at": "2026-12-26T20:33:13Z",
        "uptime_seconds": 18361,
        "round_active": True,
        "market_round_active": True,
        "position_round_active": True,
        "current_stage": "review_open_positions",
    }

    async def recent_activity(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"heartbeat_age_seconds": 1}

    monkeypatch.setattr(dashboard, "_load_trading_runtime_status", lambda: snapshot)
    monkeypatch.setattr(dashboard, "_recent_trading_activity_stats", recent_activity)
    stats = await dashboard._split_process_trading_stats("paper")
    assert stats["running"] is False
    assert stats["started_at"] is None
    assert stats["uptime_seconds"] == stats["round_running_seconds"] == 0
    assert not any(stats[key] for key in ("round_active", "market_round_active", "position_round_active"))
    assert stats["current_stage"] == "stopped"
    assert stats["runtime_status"]["uptime_seconds"] == 18361


def test_dashboard_runtime_stats_do_not_regress_from_ws_packets() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")

    assert "function parsedRuntimeSeconds" in script
    assert "function updateRuntimeClock" in script
    assert "state.runtimeStartedAt = null;" in script
    assert "uptimeEl.textContent = '未运行'" in script
    assert "if (stats?.running === false) return '服务未运行';" in script
    assert "&runtime-health=20261231" in html
    assert "setInterval(updateRuntimeClock, 1000);" in script
    assert "updateStats(data.stats || {}, 'ws')" in script
    assert "updateStats(normalizedData, 'summary')" in script
    assert "state.lastStatsSource === 'summary'" in script
    assert "!hasRuntimeFields" in script
    assert "stats.started_at ||" in script
    assert "stats.last_heartbeat_at ||" in script
    assert 'id="status-market-stage"' in html
    assert 'id="status-position-stage"' in html
    assert "function scopedStageText" in script
    assert "function loopErrorScopeLabel" in script
    assert "return stageLabelText(stage, '', stats?.running);" in script
    assert "learning: '刷新策略学习上下文'" in script
    assert "市场分析线程：" in script
    assert "持仓复盘线程：" in script
    assert "position analysis task cancelled during" in script
    assert "position analysis round exceeded its watchdog" in script
    assert "持仓复盘达到保护性时限" in script
    assert "position analysis round stopped during" in script
    assert "持仓复盘随服务停止而结束" in script
    assert "持仓复盘任务被外部取消" in script
    assert "market_current_stage" in script
    assert "position_current_stage" in script
    assert "strategy_context:" in script
    assert 'id="status-okx-sync"' in html
    assert "function okxAuthoritativeSyncLabel" in script
    assert "okx_authoritative_sync" in script
    assert "OKX权威事实同步正常" in script
    assert "OKX权威事实同步异常" in script
    assert "dailyPnlMissingSnapshotNotice" in script


def test_live_mode_switch_requires_known_missing_okx_config() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "liveConfigured: null" in script
    assert "if (mode === 'live' && state.okxConfig?.liveConfigured === false)" in script
    assert "const knownMissing = state.okxConfig?.liveConfigured === false" in script
    assert "button.classList.toggle('needs-config', knownMissing)" in script
    assert "后端会在切换前再次校验" in script
    assert "请先配置 API Key、API Secret 和 Passphrase" in script


def test_dashboard_internal_api_requests_handle_auth_expiry() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    allowed_raw_fetches = {
        "const res = await fetch(url, { cache: 'no-store', ...(controller ? { signal: controller.signal } : {}) });",
        "const res = await fetch(url, options);",
        "await fetch('/api/auth/logout', dashboardWriteOptions({",
    }

    for line in script.splitlines():
        stripped = line.strip()
        if "fetch(" in stripped:
            assert stripped in allowed_raw_fetches or "fetchWithAuth(" in stripped
    assert "fetchWithAuth('/api/settings/okx/balance'" in script
    assert "fetchWithAuth('/api/control/mode'" in script
    assert "fetchWithAuth('/api/settings/okx'" in script
    assert "www.okx.com/api/v5" not in script


def test_position_history_uses_okx_grouped_ledger_linked_orders_modal() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert "关联订单" in html
    assert 'id="position-linked-orders-modal-overlay"' in html
    assert 'id="position-linked-orders-modal-body"' in html
    assert "平仓来源" in html
    assert 'colspan="12"' in html
    assert "positionLinkedOrdersByGroup" in script
    assert "linked_fills" in script
    assert "linked_order_count" in script
    assert "evidence_complete" in script
    assert "close_origin_label" in script
    assert "position-close-origin" in script
    assert "function openPositionLinkedOrdersModal" in script
    assert "function closePositionLinkedOrdersModal" in script
    assert "function compactIdentifier" in script
    assert "identifierCell(fill.trade_id" in script
    assert "position-linked-trade-id" in script
    assert ".js-position-linked-orders" in script
    assert ".position-ledger-summary" in style
    assert ".position-linked-orders-table-wrap" in style
    assert "table-layout: fixed" in style
    assert "text-overflow: ellipsis" in style


def test_position_pnl_cells_open_fee_and_funding_breakdown() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert "<th>资金费</th>" not in html
    assert "<th>总盈亏</th>" not in html
    assert 'colspan="11"' in html
    assert "js-open-position-pnl" in script
    assert "js-position-pnl-detail" in script
    assert "function positionPnlBreakdownHtml" in script
    pnl_block = script[
        script.index("function positionPnlBreakdownHtml") : script.index(
            "function positionPnlPopoverPosition"
        )
    ]
    assert "已实现盈亏" in pnl_block
    assert "浮动盈亏" in pnl_block
    assert "平仓收益" in pnl_block
    assert "资金费" in pnl_block
    assert "手续费" in pnl_block
    assert "floatingPnl + fundingFee - fee" in pnl_block
    assert "isOpenPosition ? floatingPnl : closeFillPnl" in pnl_block
    assert "盈亏金额（浮动）" not in pnl_block
    assert "总盈亏（浮动 + 资金费）" not in pnl_block
    assert ".position-pnl-link" in style
    assert ".position-pnl-breakdown > div" in style
    assert "position-pnl-popover" in html
    assert "positionPnlPopoverPosition" in script
    assert (
        "openPositionPnlPopover(Number(pnlButton.dataset.positionIndex || 0), pnlButton)" in script
    )
    assert "position-pnl-popover-close" in script


def test_position_history_separates_confirmed_close_from_official_settlement() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "function isOfficialClosedPositionSettlement" in script
    assert "function isPendingClosedPositionSettlement" in script
    assert (
        "['lifecycle_open', 'identity_unresolved', 'evidence_unresolved', 'pending_authority', 'stopped_waiting']"
        in script
    )
    assert "return Boolean(position?.settlement_display_state)" not in script
    assert "function closedPositionEvidenceLabel" in script
    assert "pending_settlement_count" in script
    assert "settlementPending || pnl === null" in script
    assert "position.settlement_explanation" in script
    assert "positions_history_no_matching_row" in script
    assert "official_position_history_identity_unresolved" in script
    assert "\\u5f85\\u5bf9\\u8d26" not in script
    assert "\\u8ba2\\u5355\\u8865\\u5168\\u4e2d" in script
    assert "\\u5df2\\u5b98\\u65b9\\u7ed3\\u7b97" in script


def test_position_history_close_origin_prefers_authoritative_protection_and_liquidation() -> None:
    stop_order = SimpleNamespace(
        decision_id=101,
        exchange_order_id="okx-stop-order",
        okx_raw_fills={
            "protection_execution": {
                "lifecycle_complete": True,
                "source_authority": "okx_algo_history_plus_fills_history",
                "actual_side": "sl",
            }
        },
    )

    stop = dashboard._dashboard_position_close_origin({}, [stop_order])
    liquidation = dashboard._dashboard_position_close_origin(
        {"liqPenalty": "-2.5"},
        [stop_order],
    )

    assert stop == {
        "close_origin": "stop_loss",
        "close_origin_label": "止损",
        "close_origin_source": "okx_protection_execution_lifecycle",
        "close_origin_confirmed": True,
    }
    assert liquidation["close_origin"] == "liquidation"
    assert liquidation["close_origin_label"] == "强制平仓"


def test_position_history_marks_tp_trigger_that_realized_a_slippage_loss() -> None:
    tp_order = SimpleNamespace(
        decision_id=101,
        exchange_order_id="okx-tp-order",
        okx_raw_fills={
            "protection_execution": {
                "lifecycle_complete": True,
                "source_authority": "okx_algo_history_plus_fills_history",
                "actual_side": "tp",
            }
        },
    )

    result = dashboard._dashboard_position_close_origin(
        {"pnl": "-9.327", "realizedPnl": "-9.803076"},
        [tp_order],
    )

    assert result["close_origin"] == "take_profit"
    assert result["close_origin_label"] == "止盈（滑点亏损）"
    assert result["close_origin_confirmed"] is True


def test_position_history_close_origin_fails_closed_when_evidence_is_missing() -> None:
    unknown = dashboard._dashboard_position_close_origin({}, [])
    system = dashboard._dashboard_position_close_origin(
        {},
        [
            SimpleNamespace(
                decision_id=102,
                exchange_order_id="okx-system-close",
                okx_raw_fills={},
            )
        ],
    )

    assert unknown["close_origin"] == "unknown"
    assert unknown["close_origin_label"] == "来源待确认"
    assert unknown["close_origin_confirmed"] is False
    assert system["close_origin"] == "system"
    assert system["close_origin_label"] == "系统平仓"


def test_opportunity_score_ui_prefers_expected_net_return() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "function opportunityScorePrimaryReturn" in script
    assert "completedLocalTrade" in script
    assert "fetchJSON('/api/model-training/registry')" in script
    assert "OKX 实际费后收益样本" in script
    assert "const net = Number(score.expected_net_return_pct);" in script
    assert "if (Number.isFinite(net)) return { label: '预期净收益', value: net };" in script
    assert "function opportunityScoreFormulaItems" in script
    assert "function opportunityScoreFormulaHtml" in script
    assert "净收益拆解" in script
    assert "只参与证据评分" in script
    assert "AI贡献" in script
    assert "最终净收益" in script
    assert "预期收益：${opportunityScoreValue(score.expected_return_pct, 4)}%" not in script
    assert "`预期收益 ${opportunityScoreValue(score.expected_return_pct, 4)}%`" not in script
    assert "原始" in script


def test_model_distribution_ui_reads_only_standardized_contract_fields() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "function standardizedReturnDistribution" in script
    assert "function distributionSummaryText" in script
    for field in (
        "raw_expected_return_pct",
        "objective_expected_return_pct",
        "lower_quantile_return_pct",
        "dispersion_pct",
        "tail_loss_probability",
        "tail_loss_scale_pct",
    ):
        assert field in script
    assert "best_expected_return_pct" not in script
    assert "pred.long_expected_return_pct" not in script
    assert "pred.short_expected_return_pct" not in script
    assert "sentiment.expected_return_from_sentiment_pct" not in script
    assert "heuristic_fallback_available" not in script


def test_opportunity_score_execution_state_uses_final_status() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "function opportunityScoreExecutionState" in script
    assert "最终未执行" in script
    assert "执行检查中" in script
    assert "已进入执行队列" not in script


def test_system_audit_model_training_distinguishes_optional_sources() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "optional_source_warnings" in script
    assert "可选增强源" in script
    assert "硬故障" in script
    assert "学习观察" in script


def test_decision_detail_explains_fee_after_return_formula() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert "function decisionMetricItem" in script
    assert "decision-score-grid" in script
    assert "decision-score-reason" in script
    assert "decision-score-formula" in script
    assert "decision-score-formula-grid" in script
    opportunity_start = script.index("function opportunityScoreBlock")
    opportunity_end = script.index("function showDecisionReason", opportunity_start)
    opportunity_block = script[opportunity_start:opportunity_end]
    assert "<br>" not in opportunity_block
    assert "function opportunityScorePrimaryReturn" in script
    assert "function opportunityScoreFormulaItems" in script
    assert "function opportunityScoreFormulaHtml" in script
    assert "opportunityScorePrimaryReturn(score)" in opportunity_block
    assert "observed_not_in_formula" in script
    assert "dynamicEvidenceBlock" not in script
    assert ".decision-score-grid" in style
    assert ".decision-score-metric" in style
    assert ".decision-score-formula" in style
    assert ".decision-score-formula-grid" in style
    assert "max-width: calc(100vw - 28px);" in style
    assert "max-height: calc(100vh - 28px);" in style
    assert "flex: 1 1 auto;" in style
    assert "overflow-x: hidden;" in style
    assert "overflow-wrap: anywhere;" in style
    assert "grid-template-columns: repeat(auto-fit, minmax(min(100%, 240px), 1fr));" in style
    assert "grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));" in style
    assert ".decision-score-formula-item:nth-child(2)" in style
    assert "grid-column: 1 / -1;" in style
    assert ".modal.modal-wide .modal-body" in style
    assert ".decision-detail-stack" in style
    assert "width: min(1480px, calc(100vw - 28px));" in style
    assert ".modal.modal-wide .decision-score-grid" in style
    assert ".decision-score-formula-item:nth-child(4)" in style
    assert "净收益拆解" in script
    assert "只参与证据评分" in script


def test_opening_funnel_profit_expectancy_is_not_exchange_error() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert (
        dashboard._opening_funnel_reason_bucket(
            "候选逻辑暂未满足执行条件：实际下单方向做多预期净收益 -0.0410% 不为正，系统禁止提交开仓订单"
        )
        == "profit_expectancy"
    )
    assert (
        dashboard._opening_funnel_reason_bucket("OKX API timeout while submitting order")
        == "execution_or_exchange"
    )
    assert (
        dashboard._opening_funnel_reason_bucket(
            "下单前价格已比分时分析下跌 0.54%，超过允许偏移 0.50%。系统已即时刷新该币种行情复核，但偏移仍过大或盘口/动量未通过复核；为避免追空，本次不执行。"
        )
        == "risk_or_precheck"
    )
    assert "profit_expectancy: '收益期望'" in script


def test_agent_skill_detail_uses_readable_card_layout() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert "analysis-agent-skills-grid" in script
    assert "analysis-skill-data-grid" in script
    assert "analysis-skill-data-row" in script
    assert "analysis-skill-data-key" in script
    assert "analysis-skill-data-value" in script
    assert '<div class="analysis-resolution-item analysis-skill-item">' not in script
    assert "analysis-skill-data-chip" not in script
    assert "analysis-skill-data-chip" not in style
    assert ".analysis-agent-skills-grid" in style
    assert ".analysis-skill-item" in style
    assert ".analysis-skill-head" in style
    assert ".analysis-skill-badges" in style
    assert ".analysis-skill-reason" in style
    assert ".analysis-skill-data-row" in style
    assert "overflow-wrap: anywhere" in style


def test_analysis_news_context_is_collapsed_by_default() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    news_start = script.index("function renderAnalysisNewsContext")
    news_end = script.index("function analysisExpertConfig", news_start)
    news_block = script[news_start:news_end]

    assert '<details class="analysis-news-group">' in news_block
    assert '<details class="analysis-news-group" ${directRows ?' not in news_block
    assert '<details class="analysis-news-group" ${!directRows' not in news_block
    assert "<summary>直接相关新闻<span>${directCount} 条</span></summary>" in news_block
    assert "<summary>全市场背景新闻<span>${marketCount} 条</span></summary>" in news_block


def test_dashboard_keeps_single_auto_scan_status_after_execution_account() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "mode-static-tag" not in html
    assert "mode-static-title" not in html
    assert "\u81ea\u52a8\u6a21\u5f0f</span>" not in html
    assert html.count("\u81ea\u52a8\u626b\u63cf \u00b7 \u7cfb\u7edf\u8c03\u5ea6") == 1
    assert html.index('id="live-model-name"') < html.index(
        "\u81ea\u52a8\u626b\u63cf \u00b7 \u7cfb\u7edf\u8c03\u5ea6"
    )
    assert ".mode-btn[data-scan]" not in script


def test_dashboard_status_shows_split_scheduler_intervals() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "market_loop_interval_seconds" in script
    assert "position_loop_interval_seconds" in script
    assert "market_round_time_budget_seconds" in script
    assert "配置${fmtSecondsLabel(state.decisionInterval)}" in script
    assert "市场${fmtSecondsLabel(marketInterval)}" in script
    assert "持仓${fmtSecondsLabel(positionInterval)}" in script


def test_execution_detail_fetches_step_timeline_and_self_check_ui_exists() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert "system-self-check-panel" in html
    assert 'data-page-refresh="server-monitor"' in html
    assert "repairSystemSelfCheck()" in html
    assert "fetchJSON(`/api/trades/${encodeURIComponent(Number(tradeId))}`)" in script
    assert "function renderExecutionTimeline" in script
    assert "execution-reason-primary" in script
    assert "\u6267\u884c\u539f\u56e0" in script
    assert "\u6267\u884c\u6b65\u9aa4\u8bf4\u660e" in script
    assert "function selfCheckGroupedItems" in script
    assert "function selfCheckItemHtml" in script
    assert "self-check-group-list" in script
    assert "self-check-group-grid" in script
    assert "failed_step" in script
    assert "execution_steps" in script
    assert "\u65e7\u8bb0\u5f55\u672a\u91c7\u96c6\u8017\u65f6" in script
    assert "\\u63d0\\u793a ${Number(summary.info || 0)}" in script
    assert ".execution-timeline" in style
    assert ".self-check-card" in style
    assert ".self-check-card.info" in style
    assert ".self-check-group-list" in style
    assert ".self-check-group-grid" in style
    assert ".self-check-repair-note" in style
    assert ".execution-reason-primary" in style


def test_dashboard_account_buttons_use_delegated_actions() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert 'data-dashboard-user-action="create"' in html
    assert "function initDashboardUserActions" in script
    assert "dashboardUserWriteRequest" in script
    assert 'data-dashboard-user-action="edit"' in script
    assert "data-dashboard-user-action=\"${active ? 'deactivate' : 'activate'}\"" in script
    assert 'data-dashboard-user-action="delete"' in script
    assert 'onclick="openDashboardUserModal' not in script
    assert 'onclick="setDashboardUserActive' not in script
    assert 'onclick="deleteDashboardUser' not in script


def test_server_monitor_splits_model_and_platform_panels() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert 'data-server-monitor-tab="model"' in html
    assert 'data-server-monitor-tab="self-check"' in html
    assert 'data-server-monitor-tab="platform"' in html
    assert 'id="server-monitor-panel-self-check"' in html
    assert "\u5927\u6a21\u578b\u670d\u52a1\u5668" in html
    assert "\u5e73\u53f0\u670d\u52a1\u5668" in html
    assert "platform-server-overview" in html
    assert "function renderPlatformServerMonitor" in script
    assert "serverMonitorTab: 'self-check'" in script
    assert "function refreshServerMonitorPage" in script
    assert "serverMonitorRefreshInFlight" in script
    assert "platform_server" in script
    assert "const visibleServices = Array.from(" in script
    assert "services.reduce((map, service) =>" in script
    assert "'redis-server.service': 'Redis'" in script
    assert "'redis.service': 'Redis'" in script
    assert ".server-monitor-tabs" in style


def test_system_audit_displays_issue_ledger() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")

    assert 'id="system-audit-issue-ledger"' in html
    assert "function renderSystemAuditIssueLedger" in script
    assert "issue_ledger" in script
    assert "已修复" in script
    assert "未修复" in script
    assert "历史观察" in script
    assert "当前未修复" in script
    assert "当前正常" in script
    assert "summary.unresolved" in script
    assert "summary.observing" in script
    assert "summary.fixed" in script
    assert "data.issue_ledger?.summary" in script
    assert "ledgerSummary.unresolved" in script
    assert ".system-audit-ledger-grid" in style
    assert ".system-audit-ledger-column" in style
    assert ".system-audit-ledger-item" in style
    assert ".server-monitor-self-check-actions" in style
    assert ".server-monitor-panel.active" in style
    assert "MODEL_PUBLIC_HOST" not in script
    assert "'qwen3-14b-trade': 'platform loopback 18000'" not in script
    assert "'deepseek-r1-14b-risk': 'platform loopback 18002'" not in script
    assert "'BB-FinQuant-Expert-14B': 'platform loopback 18003'" not in script
    assert "qwen3.8-27b" not in script
    assert "phase3_quant_api: 'platform loopback 18001'" not in script
    assert "21840" not in script and "21841" not in script and "21842" not in script
    assert "data.model_access_host" not in script


def test_server_monitor_rendering_isolated_from_numeric_format_errors() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "dashboard.js?v=20261029-model-permission-v3" in html
    assert "const rawDigits = Number(digits);" in script
    assert "Math.max(0, Math.min(Math.trunc(rawDigits), 6))" in script
    assert "monitorNumber(tools.completed_shadow_sample_count, monitorNumber(" not in script
    assert "monitorNumber(tools.completed_trade_sample_count, monitorNumber(" not in script
    assert "Promise.allSettled([" in script
    assert "document.getElementById('server-monitor-model-runtime')" in script
    assert "document.getElementById('server-monitor-model-panel')" not in script
    assert "模型路由不匹配" in script
    assert "刷新大模型服务器监控失败" in script
    assert "刷新系统自检失败" in script


def test_server_monitor_endpoint_labels_are_status_aware() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    label_block = script[
        script.index("function runtimeEndpointStatusLabel") : script.index(
            "function runtimeEndpointSummary"
        )
    ]
    platform_block = script[
        script.index("function renderPlatformRuntimeCard") : script.index(
            "function runtimeStatusBadge"
        )
    ]
    model_block = script[
        script.index("function renderServerModelRuntime") : script.index("// --- Formatters ---")
    ]

    assert "status_category" in label_block
    assert "category === 'auth_failed'" in label_block
    assert "category === 'auth_forbidden'" in label_block
    assert "category === 'network_error'" in label_block
    assert "return '认证失败';" in label_block
    assert "return '权限拒绝';" in label_block
    assert "return '模型不匹配';" in label_block
    assert "return '模型未就绪';" in label_block
    assert "return '业务未通过';" in label_block
    assert "runtimeEndpointStatusLabel(item, { model: true })" in platform_block
    assert "runtimeEndpointStatusLabel(item)" in platform_block
    assert "runtimeEndpointStatusLabel(item, { model: true })" in model_block
    assert "runtimeEndpointStatusLabel(item)" in model_block
    assert "item.ok ? '接口异常'" not in script
    assert "endpoint_ok ? '模型不匹配' : '不可达'" not in script


def test_system_audit_root_cause_radar_is_wired() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert 'data-page="system-audit"' in html
    assert 'id="page-system-audit"' in html
    assert "系统巡检" in html
    assert "链路节点图谱" in html
    assert "根因队列" in html
    assert "巡检模块明细" in html
    assert "system-audit-grid" in html
    assert "system-audit-card-grid" in html
    assert "只做只读巡检" in html
    assert 'data-page-refresh="system-audit"' in html
    assert "systemAuditStatus: null" in script
    assert "let systemAuditRefreshInFlight = null" in script
    assert "const warming = String(data?.status || '').toLowerCase() === 'warming'" in script
    assert "Cold starts and explicit refreshes need a short poll interval" in script
    assert (
        "if (page === 'system-audit') return fetchSystemAudit({ force: options.refresh === true });"
        in script
    )
    assert "if (isPageActive('system-audit'))" in script
    assert "fetchJSON('/api/system-audit/status')" in script
    assert "function renderSystemAudit" in script
    assert "function renderSystemAuditCards" in script
    assert "function renderSystemAuditNodes" in script
    assert "function renderSystemAuditRootCauses" in script
    assert "function systemAuditCardDetailOpen" in script
    assert '<details class="system-audit-card' in script
    assert "renderSystemAuditNodes(data.nodes)" in script
    assert "system-audit-node-flow" in script
    assert "system-audit-node-checks" in script
    assert "做空保守修正样本" not in script
    assert "short_conservative_adjustment_samples" not in script
    assert "short_released_adjustment_samples" not in script
    assert "function systemAuditShadowMissedOpportunityDetails" in script
    assert (
        script.index("function systemAuditGenericDetailsHtml")
        < script.index("function systemAuditShadowMissedOpportunityDetails")
        < script.index("function systemAuditCardDetailsHtml")
    )
    generic_body = script[
        script.index("function systemAuditGenericDetailsHtml") : script.index(
            "function systemAuditShadowMissedOpportunityDetails"
        )
    ]
    assert "Object.entries(details)" in generic_body
    assert "systemAuditShadowMissedOpportunityDetails" not in generic_body
    assert "shadow_missed_opportunity" in script
    assert "Fee-after return observations" in script
    assert "Observed groups" in script
    assert "cannot authorize entry" in script
    assert "Blocked reason counts" in script
    assert "系统巡检接口请求失败" in script
    assert "补历史仓位、重启服务、批量训练等动作必须人工确认" in script
    assert ".system-audit-grid" in style
    assert ".system-audit-section-head" in style
    assert ".system-audit-card-grid" in style
    assert ".system-audit-node-grid" in style
    assert ".system-audit-node" in style
    assert ".system-audit-card" in style
    assert ".system-audit-root-cause" in style
    assert ".system-audit-health-strip" in style
    assert "overflow-wrap: anywhere;" in style


def test_system_audit_nodes_use_state_aware_display_status() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    display_status_block = script[
        script.index("function systemAuditDisplayStatus") : script.index(
            "function systemAuditValueText"
        )
    ]
    node_block = script[
        script.index("function renderSystemAuditNodes") : script.index(
            "function renderSystemAudit()"
        )
    ]
    card_block = script[
        script.index("function renderSystemAuditCards") : script.index(
            "function renderSystemAuditNodes"
        )
    ]

    assert "if (item.display_status) return item.display_status;" in display_status_block
    assert "if (state === 'observing') return 'warning';" in display_status_block
    assert "const displayStatus = systemAuditDisplayStatus(node);" in node_block
    assert "systemAuditTone(systemAuditDisplayStatus(left))" in node_block
    assert "systemAuditStatusLabel(displayStatus)" in node_block
    assert "systemAuditTone(card.status)" in card_block
    assert "systemAuditDisplayStatus(card)" not in card_block


def test_system_audit_static_assets_keep_new_version() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")

    assert "dashboard.css?v=20260828-training-effectiveness-layout-v1" in html
    assert "dashboard.js?v=20261029-model-permission-v3" in html
    assert "dashboard.css?v=20260621-data-sync" not in html
    assert "dashboard.js?v=20260621-data-sync" not in html


def test_trading_settings_show_threshold_governance_catalog() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert "阈值治理与手动配置说明" in html
    assert "手动硬风控上限" not in html
    assert 'id="cfg-max-position-pct"' not in html
    assert 'id="cfg-max-leverage"' not in html
    assert 'id="cfg-max-daily-loss-pct"' not in html
    assert 'id="cfg-hard-stop-loss-pct"' not in html
    assert 'id="cfg-max-open-positions-per-model"' not in html
    assert 'id="cfg-max-same-symbol-positions-per-side"' not in html
    assert 'id="threshold-governance-summary"' in html
    assert 'id="threshold-governance-strip"' in html
    assert 'id="threshold-governance-strip-text"' in html
    assert 'id="threshold-manual-count"' in html
    assert 'id="threshold-auto-count"' in html
    assert 'id="threshold-hard-count"' in html
    assert 'id="threshold-removed-count"' in html
    assert 'id="threshold-manual-editable"' in html
    assert 'id="threshold-service-controls"' in html
    assert 'id="threshold-auto-tunable"' in html
    assert 'id="threshold-manual-hard-guards"' in html
    assert 'id="threshold-removed-deprecated"' in html

    assert "function fetchThresholdCatalog" in script
    assert "fetchJSON('/api/settings/threshold-catalog')" in script
    assert "if (selected === 'trading') loaders.push(fetchTradingParams);" in script
    assert "renderThresholdCatalogList('threshold-manual-editable'" in script
    assert "renderThresholdCatalogList('threshold-auto-tunable'" in script
    assert "renderThresholdCatalogList('threshold-removed-deprecated'" in script
    assert "threshold-governance-strip-text" in script
    assert "setCount('threshold-manual-count'" in script
    assert "setCount('threshold-hard-count'" in script
    assert "body.max_position_pct = pct / 100;" not in script
    assert "body.max_leverage = leverage;" not in script
    assert "body.max_daily_loss_pct = pct / 100;" not in script
    assert "body.hard_stop_loss_pct = pct / 100;" not in script
    assert "body.max_open_positions_per_model = value;" not in script
    assert "body.max_same_symbol_positions_per_side = value;" not in script
    assert "硬风险上限不会自动放松" in script
    assert "自动调度项不放进手动输入框" in script

    assert ".threshold-governance-grid" in style
    assert ".threshold-governance-strip" in style
    assert ".threshold-governance-impact" in style


def test_data_collection_page_is_wired_to_api_and_safe_layout() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(encoding="utf-8")

    assert 'data-page="data-collection"' in html
    assert 'id="page-data-collection"' in html
    assert "\u6570\u636e\u91c7\u96c6\u7ba1\u7406" in html
    assert "\u5916\u90e8\u4e8b\u4ef6\u91c7\u96c6\u8bbe\u7f6e" in html
    assert 'data-settings-tab="external-events"' in html
    assert 'data-settings-section="external-events"' in html
    assert html.index('data-settings-tab="models"') < html.index(
        'data-settings-tab="external-events"'
    )
    assert html.index('data-settings-tab="external-events"') < html.index(
        'data-settings-tab="vector-memory"'
    )
    assert html.index('data-settings-tab="vector-memory"') < html.index(
        'data-settings-tab="security"'
    )
    page_start = html.index('id="page-data-collection"')
    page_end = html.index('id="page-server-monitor"')
    settings_start = html.index('data-settings-section="models"')
    settings_end = html.index('data-settings-section="external-events"')
    external_start = html.index('data-settings-section="external-events"')
    external_end = html.index('data-settings-section="vector-memory"')
    vector_start = html.index('data-settings-section="vector-memory"')
    vector_end = html.index('data-settings-section="security"')
    data_page_html = html[page_start:page_end]
    model_settings_html = html[settings_start:settings_end]
    external_settings_html = html[external_start:external_end]
    vector_settings_html = html[vector_start:vector_end]
    assert "\u542f\u7528 Scrapling \u5916\u90e8\u4e8b\u4ef6\u91c7\u96c6" not in data_page_html
    assert "\u542f\u7528 Scrapling \u5916\u90e8\u4e8b\u4ef6\u91c7\u96c6" not in model_settings_html
    assert "\u542f\u7528 Scrapling \u5916\u90e8\u4e8b\u4ef6\u91c7\u96c6" in external_settings_html
    assert "点击“填入推荐源”会同步保存推荐源和每轮源数量" in external_settings_html
    assert "applyRecommendedDataCollectionSources()" in external_settings_html
    assert 'id="data-external-source-list"' in external_settings_html
    assert 'id="data-external-sources"' not in external_settings_html
    assert "data-data-collection-setting" in external_settings_html
    assert 'id="data-cryptopanic-api-key"' in external_settings_html
    assert 'id="data-coinmarketcal-api-key"' in external_settings_html
    assert 'id="data-newsapi-api-key"' in external_settings_html
    assert external_settings_html.count('autocomplete="new-password"') == 3
    assert "\u5411\u91cf\u8bb0\u5fc6\u8bbe\u7f6e" in vector_settings_html
    assert 'id="vector-memory-enabled"' in vector_settings_html
    assert 'id="vector-memory-status-panel"' in vector_settings_html
    assert 'data-page-refresh="data-collection"' in html
    assert "saveDataCollectionSettings()" in html
    assert "if (page === 'data-collection') return fetchDataCollectionStatus();" in script
    assert "if (isPageActive('data-collection'))" in script
    assert "fetchDataCollectionStatus({ silent: true });" in script
    assert "() => fetchDataCollectionSettings({ silent: true })" in script
    assert "selected === 'external-events'" in script
    assert "selected === 'vector-memory'" in script
    assert "selected === 'models') fetchDataCollectionStatus" not in script
    assert "applyRecommendedDataCollectionSources" in script
    assert "recommended_external_event_sources" in script
    assert "initDataCollectionSettingsForm()" in script
    assert "dataCollectionSettingsDirty" in script
    assert "dataCollectionSettingsLoaded: false" in script
    assert (
        "if (!state.dataCollectionSettingsLoaded || state.dataCollectionSettingsSaving) return;"
        in script
    )
    assert "const firstHydration = !state.dataCollectionSettingsLoaded;" in script
    assert "state.dataCollectionSettingsLoaded = true;" in script
    assert "已阻止保存空表单" in script
    assert "markDataCollectionSettingsDirty" in script
    assert "options.forceSettings === true" in script
    assert "正在保存到后端配置" in script
    assert "await saveDataCollectionSettings({" in script
    assert "options.successMessage" in script
    assert "renderDataCollectionSourceManager" in script
    assert "addDataCollectionSource" in script
    assert "removeDataCollectionSource" in script
    assert "data-source-editor-status" in script
    assert "source.valid === false" in script
    assert "cryptopanic_api_key" in script
    assert "groupDataCollectionSources" in script
    assert "fetchJSON('/api/data-collection/status')" in script
    assert "dataCollectionWarmupTimer" in script
    assert "正在读取真实采集数据" in script
    assert "fetchJSON('/api/data-collection/settings')" in script
    assert 'id="data-collection-feature-coverage"' in html
    assert "renderDataCollectionFeatureCoverage" in script
    assert "feature_coverage" in script
    assert "缺失特征" in script
    assert "中性阻断" in script
    assert ".data-feature-coverage-grid" in style
    assert ".data-feature-row" in style
    assert "postJSON('/api/data-collection/settings', body)" in script
    assert "renderDataCollectionDashboard({ forceSettings: true })" not in script
    assert "fetchJSON('/api/vector-memory/status')" in script
    assert "postJSON('/api/vector-memory/clear', {})" in script
    assert "postJSON('/api/vector-memory/reindex', {})" in script
    assert "清空旧索引" in html
    assert "三期新样本向量索引" in html
    assert "三期新样本" in script
    assert "启用前请先清空旧索引" in script
    assert "等待三期新样本重新索引" in script
    assert "立即刷新索引" in vector_settings_html
    assert "renderAnalysisVectorMemory" in script
    assert "\u975e\u786c\u62e6\u622a" in script
    assert "\u5f71\u54cd ${deltaLabel}" in script
    assert ".analysis-note-positive" in style
    assert ".analysis-note-warning" in style
    assert "unknown: '\u5df2\u8fde\u63a5'" in script
    assert "collectionStatusLabel" in script
    assert "readDataCollectionSources" in script
    assert ".data-collection-health-strip" in style
    assert ".settings-data-collection-card" in style
    assert ".data-source-line" in style
    assert ".data-source-editor-row" in style
    assert ".data-source-editor-status" in style
    assert "dashboard.css?v=20260828-training-effectiveness-layout-v1" in html
    assert "dashboard.js?v=20261029-model-permission-v3" in html
    assert "overflow-wrap: anywhere;" in style


def test_strategy_learning_candidate_lab_prevents_card_overflow() -> None:
    style = (PROJECT_ROOT / "web_dashboard/static/css/strategy_learning.css").read_text(
        encoding="utf-8"
    )
    dashboard_style = (PROJECT_ROOT / "web_dashboard/static/css/dashboard.css").read_text(
        encoding="utf-8"
    )

    assert "grid-template-columns: repeat(auto-fit, minmax(min(100%, 380px), 1fr));" in style
    assert "grid-template-columns: repeat(auto-fit, minmax(126px, 1fr));" in style
    assert "grid-template-columns: repeat(auto-fit, minmax(min(100%, 142px), 1fr));" in style
    assert ".strategy-learning-profile-chips span" in style
    assert ".strategy-learning-event-list" in style
    assert ".strategy-learning-empty" in style
    assert "#page-strategy-learning .analysis-section-subtitle" in style
    assert ".strategy-learning-guard-state span," in style
    assert "text-overflow: clip;" in style
    assert "overflow-wrap: anywhere;" in style
    assert "white-space: normal;" in style
    assert "/* Strategy learning console */" not in dashboard_style
    assert ".strategy-learning-profile-list {" not in dashboard_style
    assert ".strategy-learning-event-list {" not in dashboard_style
    assert "strategy_learning.css?v=20260715-profit-evidence" in (
        PROJECT_ROOT / "web_dashboard/static/index.html"
    ).read_text(encoding="utf-8")
    assert (
        "text-overflow: ellipsis;"
        not in style[
            style.index(".strategy-learning-profile-footer") : style.index(
                ".strategy-learning-guard-state"
            )
        ]
    )


def test_position_history_symbol_variants_include_okx_swap_suffix() -> None:
    variants = dashboard._dashboard_symbol_query_variants({"OP/USDT"})

    assert "OP/USDT:USDT" in variants
    assert "OP-USDT-SWAP" in variants


def test_position_history_does_not_treat_split_batches_as_partial() -> None:
    script = (PROJECT_ROOT / "web_dashboard/api/dashboard.py").read_text(encoding="utf-8")

    assert "Order.symbol.in_(close_symbol_variants)" in script
    assert 'int(group.get("split_count") or 1) > 1' not in script


def test_analysis_timing_deduplicates_final_expert_rows() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "function analysisFinalModelTimings" in script
    assert "function analysisSharedBatchCalls" in script
    assert "const finalModelTimings = analysisFinalModelTimings(modelTimings);" in script
    assert "const sharedBatchCalls = analysisSharedBatchCalls(modelTimings);" in script
    assert "modelTimings.map(item =>" not in script
    assert "finalModelTimings.map(item =>" in script
    assert "if (item.shared_batch_call || item.batch_expert) return;" in script


def test_dashboard_market_uses_open_position_snapshot_contract() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "function marketOpenPositions" in script
    assert "market.open_positions" in script
    assert "marketPositions.length" in script
    assert "buildTickersFromPositions(marketPositions)" in script


@pytest.mark.asyncio
async def test_display_open_position_symbols_never_falls_back_to_local_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def local_symbols(_mode: str | None = None) -> set[str]:
        raise AssertionError("Phase 3 current-position display must not use local DB fallback")

    async def exchange_symbols(_mode: str | None = None) -> set[str]:
        return set()

    monkeypatch.setattr(dashboard, "_get_open_position_symbols", local_symbols)
    monkeypatch.setattr(dashboard, "_get_exchange_open_position_symbols", exchange_symbols)

    assert await dashboard._get_display_open_position_symbols("paper") == set()


def test_opening_funnel_request_failure_uses_unavailable_fallback() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    fetch_block = script[
        script.index("async function fetchOpeningFunnel") : script.index(
            "function renderOpeningFunnelUnavailable"
        )
    ]

    assert "try {" in fetch_block
    assert (
        "renderOpeningFunnelUnavailable({ detail: err?.message || '开仓漏斗接口请求失败' })"
        in fetch_block
    )


def test_local_ml_dashboard_request_failure_degrades_per_endpoint() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    fetch_block = script[
        script.index("async function fetchMLSignalDashboard") : script.index(
            "function renderMLSignalDashboard"
        )
    ]

    assert "fetchJSON('/api/ml-signal/status').catch(err => ({" in fetch_block
    assert "status: 'request_error'" in fetch_block
    assert "fetchJSON('/api/local-ai-tools/status').catch(err => ({" in fetch_block
    assert "本地 ML 状态接口请求失败" in fetch_block
    assert "本地量化工具状态接口请求失败" in fetch_block


def test_local_ml_registry_warmup_is_bounded_and_not_rendered_as_service_failure() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")

    assert "scheduleModelTrainingRegistryRefresh" in script
    assert "modelTrainingRegistryRefreshAttempts >= 3" in script
    assert "diagnostic_warming: '状态加载中'" in script
    assert "Revision（可选）" in html
    assert "供应商未提供时留空" in html


def test_training_dashboard_distinguishes_transient_model_warmup_from_failure() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/training.js").read_text(encoding="utf-8")

    assert "function transientModelState(ml)" in script
    assert "if (transientModelState(ml)) return '状态刷新中';" in script
    assert "模型状态正在刷新，暂不判定为不可用。" in script
    assert "snapshot.status === 'warming'" in script
    assert "transient ? '状态刷新中'" in script


def test_training_dashboard_prefers_latest_training_quality_version() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/training.js").read_text(encoding="utf-8")

    assert "最新训练数据质量版本" in script
    assert "当前生效产物质量版本" in script
    assert "localTools.latest_training_data_quality_version" in script


def test_fetch_json_throws_errors_so_page_fallbacks_run() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    fetch_block = script[
        script.index("async function fetchJSON") : script.index(
            "function cancelInflightJSONRequest"
        )
    ]

    assert "const responseText = await res.text();" in fetch_block
    assert "data = JSON.parse(responseText);" in fetch_block
    assert "服务返回空响应，未收到 JSON 数据" in fetch_block
    assert "服务返回了无效或不完整的 JSON 数据" in fetch_block
    assert "redirectToLogin(message);" in fetch_block
    pnl_block = script[
        script.index("async function fetchPnlHistory") : script.index(
            "async function fetchDailyPnlRecords"
        )
    ]
    assert (
        "!data.history || typeof data.history !== 'object' || Array.isArray(data.history)"
        in pnl_block
    )
    assert "scheduleDashboardSectionRetry('pnl', fetchPnlHistory);" in pnl_block
    assert "throw new Error(message);" in fetch_block
    assert "throw new Error(apiErrorText(data, res.statusText || '请求失败'));" in fetch_block
    assert "throw e;" in fetch_block
    assert "return null;" not in fetch_block


def test_dashboard_summary_poll_recovers_without_browser_reload() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "const JSON_REQUEST_TIMEOUT_MS = 20000;" in script
    assert "controller.abort();" in script
    assert "inflightJSONRequests.delete(requestKey);" in script
    assert "Dashboard summary refresh failed; the next poll will retry automatically." in script
    assert (
        "document.addEventListener('visibilitychange', recoverDashboardSummaryPolling);" in script
    )
    assert "window.addEventListener('online', recoverDashboardSummaryPolling);" in script


def test_dashboard_refresh_failures_are_visible_and_retry_without_dropping_stale_data() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")
    summary_block = script[
        script.index("async function fetchDashboardSummary") : script.index(
            "function preserveLastGoodAccountBalance"
        )
    ]

    assert 'id="dashboard-refresh-status"' in html
    assert 'aria-live="polite"' in html
    assert "function renderDashboardRefreshStatus()" in script
    assert "function dashboardPageRefreshFailures(page, results)" in script
    assert "部分数据暂时无法刷新" in script
    assert "已有内容会保留" in script
    assert "scheduleDashboardSummaryRetry();" in summary_block
    assert "if (refreshState.warming) return data;" in summary_block
    assert "if (!refreshState.stale)" in summary_block
    assert "scheduleDashboardSectionRetry('pnl', fetchPnlHistory);" in script
    assert "scheduleDashboardSectionRetry('decisions', fetchRecentDecisions);" in script
    assert "scheduleDashboardSectionRetry('executions', fetchRecentExecutions);" in script
    assert "if (page === 'dashboard')" in script
    assert "const deferred = String(data?.status || '').toLowerCase() === 'deferred';" in script
    assert "|| deferred" in script


def test_dashboard_balance_error_keeps_last_successful_numeric_snapshot() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "lastFreshAccountBalances: {}" in script
    assert "function preserveLastGoodAccountBalance" in script
    assert "account.account_pnl_source === 'okx_authoritative'" in script
    assert "cacheAge <= 300 && isTemporaryBalanceError(account.balance_error)" in script
    assert "account.balance_snapshot_stale = true;" in script
    assert "account.balance_snapshot_age_seconds" in script
    assert "if (account && account.balance_error) return '--';" not in script
    assert "account.balance_error && account.balance_snapshot_stale !== true" in script
    assert "function downgradeTemporaryBalanceError" in script
    assert "function temporaryBalanceWarningText" in script
    assert "account.balance_recovery_pending = true;" in script


def test_local_ml_loss_filter_uses_backend_model_contract() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    status_block = script[
        script.index("function localModelStatus") : script.index("function mlSampleCounts")
    ]

    assert "loss_filter: 'profit_prediction'" in status_block
    assert (
        "loss_filter: ['loss_filter', 'loss_model', 'loss_probability', 'risk_filter']"
        in status_block
    )
    registry_block = script[
        script.index("function renderTrainableModels()") : script.index(
            "// ========== Profit Attribution =========="
        )
    ]
    assert "registryModels.map(model =>" in registry_block
    assert "model.runtime_available && model.identity_verified" in registry_block


def test_ml_signal_dashboard_renders_readiness_blockers() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    overview_block = script[
        script.index("function renderMLSignalOverview") : script.index(
            "function renderLocalAIToolsStatus"
        )
    ]

    assert "status.readiness || {}" in overview_block
    assert "readiness.blocking_reasons" in overview_block
    assert "live_ml_ready" in overview_block
    assert "readiness.metrics" in overview_block
    assert "dirty_sample_ratio" in overview_block
    assert "long_pr_auc" in overview_block
    assert "short_pr_auc" in overview_block


def test_dashboard_localizes_blockers_and_explains_pending_training_count() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    reason_block = script[
        script.index("const DASHBOARD_REASON_TEXT") : script.index("function mlSampleCounts")
    ]
    overview_block = script[
        script.index("function renderMLSignalOverview") : script.index(
            "function renderLocalAIToolsStatus"
        )
    ]

    assert "average_fee_after_return_not_positive: '平均费后收益不为正'" in reason_block
    assert "样本外盈亏比没有高于自然盈亏平衡线 1" in reason_block
    assert "const rawText = message || code" in reason_block
    assert "const [baseCode, ...detailParts] = code.split(':')" in reason_block
    assert "DASHBOARD_REASON_TEXT[code] || DASHBOARD_REASON_TEXT[baseCode]" in reason_block
    assert (
        "execution_position_exceeds_model_request: '成交后实际仓位超出模型请求上限" in reason_block
    )
    assert (
        "execution_notional_exceeds_authoritative_target: '实际成交名义价值超过风险合同上限"
        in reason_block
    )
    assert (
        "execution_stressed_loss_exceeds_risk_budget: '实际成交后的压力损失超过风险预算"
        in reason_block
    )
    assert "blockers.flatMap(item => String(item || '').split(','))" in script
    assert "no_model: '本地 ML 尚未注册当前模型 Artifact'" in reason_block
    assert (
        "artifact_incompatible: '当前模型 Artifact 与运行时收益监督合同不兼容，已禁止加载'"
        in reason_block
    )
    assert (
        "artifact_load_failed: '当前模型 Artifact 加载失败，已禁止用于运行时预测'" in reason_block
    )
    assert "disabled: '已禁用'" in reason_block
    assert "degraded: '证据未达标'" in reason_block
    assert "learning_only: '仅学习观察'" in reason_block
    assert (
        "artifact_activation_not_production_authorized: "
        "'当前 Artifact 可提供纸盘候选信号，尚未获得实盘权限'" in reason_block
    )
    assert "okx_executor_unavailable: 'OKX 执行器尚未初始化，无法读取保护证据'" in reason_block
    assert "risk_contract_version_missing: '历史入场记录未保存风险合同版本'" in reason_block
    assert "历史开仓订单关联的决策已不在当前保留窗口" in reason_block
    assert "/Unterminated string/i.test(rawText)" in reason_block
    assert "系统返回了未中文化的异常说明，已按问题处理" in reason_block
    assert "当前新增待训练样本" in overview_block
    assert "当前干净完成 ${samples.completedMl} - 最近已训练游标" in overview_block
    assert "map(dashboardReasonText)" in overview_block
    assert "mlMetricCard('就绪判断'" in script
    assert "mlMetricCard('本地 ML 模型资格'" in script
    assert "const paperModelEligible = ready" in script
    assert "&& status.model_bundle_available === true" in script
    assert "&& status.paper_model_eligible === true" in script
    assert "不代表纸盘服务运行或本次开仓获准" in script
    assert "mlMetricCard('实盘候选权限'" in script
    assert "const SYSTEM_AUDIT_NODE_LABELS" in script
    assert "upstream.map(systemAuditNodeLabel)" in script
    assert "downstream.map(systemAuditNodeLabel)" in script
    assert "adjustments.map(item => escHtml(dashboardReasonText(item)))" in script
    assert "function mlArtifactEvidenceMissingText(status)" in script
    assert "status.model_load_diagnostic?.code || status.status" in script
    assert "Artifact 不兼容，运行时未加载" in script
    assert ": dashboardReasonText(readinessState);" in script
    assert "dashboardReasonText(readiness.state || status.readiness_state || '证据缺失')" in script


def test_dashboard_localizes_okx_settlement_reconciliation_gaps() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "close_fill_contracts_history_mismatch: 'OKX 平仓成交数量与仓位历史记录不一致" in script
    assert "close_fill_contract_history_mismatch: 'OKX 平仓成交数量与仓位历史记录不一致" in script
    assert "order_fee_total_mismatch: 'OKX 成交单手续费合计与仓位历史手续费不一致" in script
    assert "证据未完整：" in script
    assert "average_net_return_after_all_cost_not_positive: '平均费后收益不为正'" in script
    assert "系统诊断代码：${code}" in script
    assert "系统发现一项未确认的结算数据，已暂不纳入训练" not in script


def test_dashboard_static_bundle_version_tracks_local_ml_evidence_renderer() -> None:
    html = (PROJECT_ROOT / "web_dashboard/static/index.html").read_text(encoding="utf-8")

    assert "/static/js/dashboard.js?v=20261029-model-permission-v3" in html
    assert "audit-copy=20261114" in html
    assert "/static/js/charts.js?v=20261114-pnl-dates" in html


def test_dashboard_splits_legacy_comma_delimited_execution_diagnostics() -> None:
    decision = SimpleNamespace(
        id=276418,
        raw_llm_response={
            "profit_risk_sizing": {
                "contract_version": "test",
                "production_eligible": False,
                "reason": (
                    "execution_notional_exceeds_authoritative_target,"
                    "execution_position_exceeds_model_request,"
                    "execution_stressed_loss_exceeds_risk_budget"
                ),
                "blockers": [
                    "execution_notional_exceeds_authoritative_target,"
                    "execution_position_exceeds_model_request,"
                    "execution_stressed_loss_exceeds_risk_budget"
                ],
                "risk_budget_usdt": 1.0,
                "planned_stressed_loss_usdt": 1.0,
                "target_notional_usdt": 1.0,
                "final_notional_usdt": 2.0,
                "current_portfolio_stressed_loss_usdt": 0.0,
                "portfolio_risk_snapshot": {
                    "current_stressed_loss_usdt": 0.0,
                    "gross_notional_usdt": 0.0,
                },
                "policy_provenance": {"contract_fingerprint": "fingerprint"},
            }
        },
    )

    contract = dashboard._dashboard_position_risk_contract(decision)

    assert contract["blockers"] == [
        "execution_notional_exceeds_authoritative_target",
        "execution_position_exceeds_model_request",
        "execution_stressed_loss_exceeds_risk_budget",
    ]


def test_ml_dashboard_separates_shadow_cost_and_actual_return_samples() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    counts_block = script[
        script.index("function mlSampleCounts") : script.index("function mlWinBar")
    ]
    overview_block = script[
        script.index("function renderMLSignalOverview") : script.index(
            "function renderTrainableModels"
        )
    ]

    assert "shadow_market_sample_count" in counts_block
    assert "shadow_counterfactual_cost_sample_count" in counts_block
    assert "actual_realized_return_sample_count" in counts_block
    assert "OKX 实际费后收益样本" in overview_block
    assert "只监督行情方向和幅度，不冒充实际收益" in overview_block
    assert "先预测毛市场机会" in overview_block


def test_server_monitor_gpu_summary_uses_all_cards() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    block = script[
        script.index("function serverMonitorGpuSummary") : script.index(
            "function renderServerMonitor"
        )
    ]

    assert "reduce((sum, gpu) => sum + Number(gpu.memory_used_mb || 0), 0)" in block
    assert "reduce((sum, gpu) => sum + Number(gpu.memory_total_mb || 0), 0)" in block
    assert "rows.length" in block
    assert "8" not in block
    assert "const gpu = (data.gpu?.gpus || [])[0] || {};" not in script
    assert "gpuSummary.memory_total_mb" in script
    assert "data.phase3_model_server_gpu || {}" in script
    assert "liveGpuRows.length ? liveGpuPayload : phase3GpuPayload" in script
    assert "卡汇总" in script


def test_data_collection_ui_explains_current_training_epoch() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "currentEpochCount" in script
    assert "旧数据参与训练" not in script
    assert "只使用当前训练纪元数据" in script
    assert "冷启动待补齐，不驱动开仓" in script
    assert "缺失/过期特征默认中性阻断" in script
    assert "当前训练纪元已重新开始；纪元前数据禁止进入新模型训练" in script
    assert "三期相似样本记忆" in script


def test_system_audit_okx_details_renders_root_cause_and_training_policy() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    okx_block = script[
        script.index("function systemAuditOkxDetailsV2") : script.index(
            "function systemAuditCardDetailsHtml"
        )
    ]

    assert "root_cause_summary" in okx_block
    assert "training_data_policy" in okx_block
    assert "OKX root causes" in okx_block
    assert "Training data policy" in okx_block
    assert "requires_training_rebuild" in okx_block
    assert "systemAuditOkxDetailsV2(details)" in script


def test_system_audit_okx_details_renders_runtime_entry_gate() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    okx_block = script[
        script.index("function systemAuditOkxDetailsV2") : script.index(
            "function systemAuditCardDetailsHtml"
        )
    ]

    assert "runtime_okx_entry_gate" in okx_block
    assert "Runtime OKX entry gate" in okx_block
    assert "Runtime OKX sync result kinds" in okx_block
    assert "Runtime OKX sync samples" in okx_block
    assert "Entry gate" in okx_block
    assert "runtimeGate.blocker" in okx_block
    assert "Requires attention" in okx_block
    assert "runtimeSampleRows" in okx_block
    assert "last_samples" in okx_block


def test_system_audit_position_price_details_render_mismatch_root_causes() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    position_block = script[
        script.index("function systemAuditPositionPriceDetails") : script.index(
            "function systemAuditStrategySignalRootCauseDetails"
        )
    ]

    assert "root_cause_summary" in position_block
    assert "local_only_positions" in position_block
    assert "exchange_only_positions" in position_block
    assert "Position mismatch root causes" in position_block
    assert "OKX position mode counts" in position_block
    assert "OKX side inference counts" in position_block
    assert "Price/PnL split samples" in position_block
    assert "Local-only open positions" in position_block
    assert "OKX-only open positions" in position_block
    assert "okx_pos_side" in position_block
    assert "okx_raw_pos" in position_block
    assert "okx_side_inference" in position_block
    assert "Raw pos" in position_block
    assert "systemAuditPositionPriceDetails(details)" in script


def test_system_audit_strategy_signal_details_render_scheduler_diagnostics() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    signal_block = script[
        script.index("function systemAuditStrategySignalRootCauseDetails") : script.index(
            "function systemAuditCardDetailsHtml"
        )
    ]

    assert "details.scheduler" in signal_block
    assert "dynamic_capacity" in signal_block
    assert "Scheduler strategy distribution" in signal_block
    assert "Scheduler flags" in signal_block
    assert "Dynamic capacity reason codes" in signal_block
    assert "Latest scheduler samples" in signal_block
    assert "strategy_learning_context_timeout" in signal_block
    assert "systemAuditStrategySignalRootCauseDetails(details)" in script


def test_ml_signal_dashboard_renders_controlled_degraded_as_observing() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    overview_block = script[
        script.index("function renderMLSignalOverview") : script.index(
            "function renderLocalAIToolsStatus"
        )
    ]

    assert "controlledReadinessDegrade" in overview_block
    assert "const readinessDisplayState = controlledReadinessDegrade" in overview_block
    assert ": dashboardReasonText(readinessState);" in overview_block
    assert (
        "const readinessTone = allowLivePositionInfluence ? 'good' : (paperModelEligible ? 'warn' : 'bad');"
        in overview_block
    )
    assert "readinessState === 'degraded' ? 'bad' : 'warn'" not in overview_block


def test_data_collection_request_failure_still_renders_error_fallback() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    fetch_block = script[
        script.index("async function fetchDataCollectionStatus") : script.index(
            "function collectionStatusTone"
        )
    ]

    assert "try {" in fetch_block
    assert "数据采集状态接口请求失败" in fetch_block
    assert "state.dataCollectionStatus = data || null;" in script
    assert "renderDataCollectionDashboard()" in script


@pytest.mark.asyncio
async def test_dashboard_tickers_do_not_fallback_to_watchlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_open_position_tickers(
        open_symbols: set[str],
        market_tickers: dict[str, Any],
        mode: str | None = None,
    ) -> dict[str, Any]:
        assert open_symbols == set()
        assert market_tickers == {"BTC/USDT": {"price": 100.0}}
        assert mode == "paper"
        return {}

    monkeypatch.setattr(
        dashboard,
        "_build_tickers_for_open_positions",
        no_open_position_tickers,
    )

    tickers = await dashboard._build_dashboard_tickers(
        set(), {"BTC/USDT": {"price": 100.0}}, "paper"
    )

    assert tickers == {}


@pytest.mark.asyncio
async def test_dashboard_tickers_return_open_position_tickers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def open_position_tickers(
        open_symbols: set[str],
        market_tickers: dict[str, Any],
        mode: str | None = None,
    ) -> dict[str, Any]:
        return {"ETH/USDT": {"price": 2500.0}}

    monkeypatch.setattr(
        dashboard,
        "_build_tickers_for_open_positions",
        open_position_tickers,
    )

    tickers = await dashboard._build_dashboard_tickers(
        {"ETH/USDT"}, {"BTC/USDT": {"price": 100.0}}, "paper"
    )

    assert tickers == {"ETH/USDT": {"price": 2500.0}}


@pytest.mark.asyncio
async def test_open_position_market_snapshot_returns_positions_and_tickers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def open_symbols(mode: str | None = None) -> set[str]:
        return {"ETH/USDT"}

    async def dashboard_tickers(
        symbols: set[str],
        market_tickers: dict[str, Any],
        mode: str | None = None,
    ) -> dict[str, Any]:
        assert symbols == {"ETH/USDT"}
        assert mode == "paper"
        return {"ETH/USDT": {"price": 2500.0}}

    async def open_positions(
        mode: str | None = None,
        ticker_overrides: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        assert mode == "paper"
        assert ticker_overrides == {"ETH/USDT": {"price": 2500.0}}
        return [
            {"symbol": "TRX/USDT", "current_price": 0.3, "is_open": True},
            {
                "symbol": "ETH/USDT",
                "side": "long",
                "current_price": 2500.0,
                "is_open": True,
            },
        ]

    monkeypatch.setattr(dashboard, "_data_service", None)
    monkeypatch.setattr(dashboard, "_get_display_open_position_symbols", open_symbols)
    monkeypatch.setattr(dashboard, "_build_dashboard_tickers", dashboard_tickers)
    monkeypatch.setattr(dashboard, "_get_display_open_positions_snapshot", open_positions)

    payload = await dashboard._build_open_position_market_snapshot("paper")

    assert payload["position_symbols"] == ["ETH/USDT"]
    assert payload["tickers"]["ETH/USDT"]["price"] == 2500.0
    assert [position["symbol"] for position in payload["open_positions"]] == ["ETH/USDT"]
    assert set(payload["tickers"]) == {"ETH/USDT"}
    assert payload["open_position_count"] == 1


@pytest.mark.asyncio
async def test_market_snapshot_builds_tickers_from_open_positions_when_feed_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def open_symbols(mode: str | None = None) -> set[str]:
        return {"ETH/USDT"}

    async def no_feed_tickers(
        symbols: set[str],
        market_tickers: dict[str, Any],
        mode: str | None = None,
    ) -> dict[str, Any]:
        return {}

    async def open_positions(
        mode: str | None = None,
        ticker_overrides: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            {
                "symbol": "ETH/USDT",
                "side": "long",
                "current_price": 2500.0,
                "entry_price": 2400.0,
                "change_24h": 1.2,
                "is_open": True,
            }
        ]

    monkeypatch.setattr(dashboard, "_data_service", None)
    monkeypatch.setattr(dashboard, "_get_display_open_position_symbols", open_symbols)
    monkeypatch.setattr(dashboard, "_build_dashboard_tickers", no_feed_tickers)
    monkeypatch.setattr(dashboard, "_get_display_open_positions_snapshot", open_positions)

    payload = await dashboard._build_open_position_market_snapshot("paper")

    assert payload["open_position_count"] == 1
    assert payload["tickers"] == {
        "ETH/USDT": {
            "price": 2500.0,
            "change_24h": 1.2,
            "volume_24h": 0.0,
            "bid": 0.0,
            "ask": 0.0,
        }
    }


@pytest.mark.asyncio
async def test_market_snapshot_keeps_nonzero_feed_change_when_position_change_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def open_symbols(mode: str | None = None) -> set[str]:
        return {"ETH/USDT"}

    async def feed_tickers(
        symbols: set[str],
        market_tickers: dict[str, Any],
        mode: str | None = None,
    ) -> dict[str, Any]:
        return {
            "ETH/USDT": {
                "price": 2500.0,
                "change_24h_pct": -2.4,
                "volume_24h": 123.0,
                "bid": 2499.0,
                "ask": 2501.0,
            }
        }

    async def open_positions(
        mode: str | None = None,
        ticker_overrides: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        assert ticker_overrides == {
            "ETH/USDT": {
                "price": 2500.0,
                "change_24h_pct": -2.4,
                "volume_24h": 123.0,
                "bid": 2499.0,
                "ask": 2501.0,
            }
        }
        return [
            {
                "symbol": "ETH/USDT",
                "side": "long",
                "current_price": 2500.0,
                "entry_price": 2400.0,
                "change_24h": 0.0,
                "is_open": True,
            }
        ]

    monkeypatch.setattr(dashboard, "_data_service", None)
    monkeypatch.setattr(dashboard, "_get_display_open_position_symbols", open_symbols)
    monkeypatch.setattr(dashboard, "_build_dashboard_tickers", feed_tickers)
    monkeypatch.setattr(dashboard, "_get_display_open_positions_snapshot", open_positions)

    payload = await dashboard._build_open_position_market_snapshot("paper")

    assert payload["tickers"]["ETH/USDT"]["change_24h"] == -2.4
    assert payload["tickers"]["ETH/USDT"]["volume_24h"] == 123.0


def test_parse_public_tickers_accepts_internal_market_state_fields() -> None:
    parsed = dashboard._parse_public_tickers(
        {
            "ETH/USDT": {
                "symbol": "ETH/USDT",
                "last_price": 2500.0,
                "change_24h_pct": -2.4,
                "volume_24h": 123.0,
                "bid": 2499.0,
                "ask": 2501.0,
            }
        },
        {"ETH/USDT"},
    )

    assert parsed["ETH/USDT"]["price"] == 2500.0
    assert parsed["ETH/USDT"]["change_24h"] == -2.4


def test_parse_public_tickers_uses_okx_swap_base_volume_for_notional() -> None:
    parsed = dashboard._parse_public_tickers(
        {
            "PEPE/USDT": {
                "symbol": "PEPE/USDT",
                "last": 0.000002355,
                "info": {
                    "instId": "PEPE-USDT-SWAP",
                    "vol24h": "5357584.8",
                    "volCcy24h": "53575848000000",
                },
            }
        },
        {"PEPE/USDT"},
    )

    assert parsed["PEPE/USDT"]["volume_24h"] == pytest.approx(53_575_848_000_000)
    assert parsed["PEPE/USDT"]["volume_24h_contracts"] == pytest.approx(5_357_584.8)
    assert parsed["PEPE/USDT"]["notional_24h_usdt"] == pytest.approx(126_171_122.04)


def test_dashboard_js_preserves_market_change_when_position_snapshot_change_is_zero() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    position_builder = script[
        script.index("function buildTickersFromPositions") : script.index(
            "function buildPositionTickers"
        )
    ]
    market_update = script[
        script.index("function updateMarketData") : script.index("function decisionSizeTitle")
    ]

    assert "const positionChange =" in position_builder
    assert "Number(positionChange) !== 0" in position_builder
    assert "const shouldKeepMarketChange =" in market_update
    assert "Number(tickerChange) === 0" in market_update
    assert "change_24h: shouldKeepMarketChange ? marketChange" in market_update


def test_position_ticker_snapshot_uses_backend_market_contract() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    snapshot_block = script[
        script.index("async function fetchPositionTickerSnapshot") : script.index(
            "function filterTickersToOpenPositions"
        )
    ]

    assert "/api/dashboard/market" in snapshot_block
    assert "updateMarketData(data, state.accounts || [])" in snapshot_block
    assert "/api/dashboard/positions" not in snapshot_block
    assert "enrichTickersFromOKX" not in snapshot_block


def test_parse_public_tickers_uses_okx_open24h_baseline() -> None:
    parsed = dashboard._parse_public_tickers(
        {
            "ETH/USDT": {
                "symbol": "ETH/USDT",
                "last": 105.0,
                "open24h": 100.0,
            }
        },
        {"ETH/USDT"},
    )

    assert parsed["ETH/USDT"]["change_24h"] == 5.0


def test_parse_public_tickers_prefers_okx_24h_change_over_sod_utc8() -> None:
    parsed = dashboard._parse_public_tickers(
        {
            "AUCTION/USDT": {
                "symbol": "AUCTION/USDT",
                "last": 3.53,
                "percentage": -0.2261164499717354,
                "info": {
                    "instId": "AUCTION-USDT-SWAP",
                    "last": "3.53",
                    "open24h": "3.538",
                    "sodUtc8": "3.53",
                },
            }
        },
        {"AUCTION/USDT"},
    )

    assert parsed["AUCTION/USDT"]["change_24h"] == pytest.approx(-0.2261164499717354)


@pytest.mark.asyncio
async def test_open_position_tickers_use_public_change_when_market_cache_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def public_tickers(symbols: set[str]) -> dict[str, Any]:
        return {
            "ETH/USDT": {
                "price": 2500.0,
                "change_24h": -1.7,
                "volume_24h": 321.0,
                "bid": 2499.0,
                "ask": 2501.0,
            }
        }

    async def exchange_marks(mode: str | None = None) -> dict[tuple[str, str], dict[str, Any]]:
        return {
            ("ETH/USDT", "long"): {
                "mark_price": 2502.0,
                "entry_price": 2400.0,
                "quantity": 1.0,
            }
        }

    monkeypatch.setattr(dashboard, "_get_public_ticker_map", public_tickers)
    monkeypatch.setattr(dashboard, "_get_exchange_position_mark_map", exchange_marks)

    tickers = await dashboard._build_tickers_for_open_positions(
        {"ETH/USDT"},
        {},
        "paper",
    )

    assert tickers["ETH/USDT"]["price"] == 2502.0
    assert tickers["ETH/USDT"]["change_24h"] == -1.7
    assert tickers["ETH/USDT"]["volume_24h"] == 321.0


def test_analysis_pre_expert_skip_contract_is_not_reported_as_model_config_error() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "function analysisPreExpertSkip" in script
    assert "expert_call_status" in script
    assert "行情预检未进入专家" in script
    assert "本轮未调用专家" in script
    assert "不是模型故障" in script
    assert "pre_expert_skipped" in script
    assert "position_fast_scan.phase" in script
    assert "未配置 API Key" in script
    assert script.index("pre_expert_skipped") < script.index("cfg && cfg.loading")
    detail_start = script.index("async function showAnalysisReason")
    detail_end = script.index("function changeAnalysisPage", detail_start)
    assert "isFastScan" not in script[detail_start:detail_end]
    assert "try {" in script[detail_start:detail_end]
    assert "renderAnalysisReasonModal(record)" in script[detail_start:detail_end]
    assert "详情渲染失败" in script[detail_start:detail_end]
    assert "function renderAnalysisReasonModal" in script[detail_start:detail_end]


def test_analysis_missing_expert_ui_does_not_infer_configuration_failure() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    reason_start = script.index("function analysisMissingExpertReason")
    reason_end = script.index("function renderAnalysisPage", reason_start)
    reason_block = script[reason_start:reason_end]

    assert "missingStatus === 'evidence_missing'" in reason_block
    assert "这不代表模型不可用" in reason_block
    assert "configuration_type === 'keyless_loopback'" in reason_block
    assert "configuration_type === 'target_local'" in reason_block
    assert "可能原因：系统设置中未启用、未配置 API Key" not in reason_block
    assert "Number(r.attempted_expert_count ?? 0)" in script
    assert "Number(record.attempted_expert_count ?? 0)" in script
    assert "调用证据缺失" in script


def test_analysis_missing_expert_ui_distinguishes_deferred_slots_from_timeouts() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    reason_start = script.index("function analysisMissingExpertReason")
    reason_end = script.index("function renderAnalysisPage", reason_start)
    reason_block = script[reason_start:reason_end]

    assert "missingStatus === 'circuit_breaker_deferred'" in reason_block
    assert "missingStatus === 'analysis_budget_deferred'" in reason_block
    assert "本轮处于熔断冷却" in reason_block
    assert "剩余分析预算不足" in reason_block
    assert "circuit_breaker_deferred" in script
    assert "analysis_budget_deferred" in script


def test_analysis_model_decision_observation_is_not_rendered_as_failure() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    decision_start = script.index("const decisionMaker = record.decision_maker || null;")
    decision_end = script.index("const latencySummary", decision_start)
    decision_block = script[decision_start:decision_end]

    assert "decisionMakerObservationOnly" in decision_block
    assert "模型裁决记录" in decision_block
    assert "仅观察" in decision_block
    assert "不参与生产裁决" in decision_block
    assert "权限说明" in decision_block
    assert "本轮未启用最终交易员" not in decision_block


def test_analysis_local_ai_tool_partial_errors_are_readable_chinese() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    start = script.index("function analysisLocalToolsRunStatus")
    end = script.index("function renderAnalysisNewsContext", start)
    block = script[start:end]

    assert "partial: '部分返回'" in block
    assert "timeout: '调用超时'" in block
    assert "analysis_budget_deferred: '预算未执行'" in block
    assert "time_series_prediction: '时序预测'" in block
    assert "sentiment_analysis: '情绪模型'" in block
    assert "读取服务器响应超时，该轮未取得结果" in block
    assert "服务器量化工具本轮预算已耗尽，后续子工具未执行" in block
    assert "服务器量化工具调用超过本轮剩余时间" in block
    assert "JSON.stringify(tools.errors)" not in block
    assert "analysisLocalToolsErrorsText(tools.errors)" in block


def test_dashboard_localizes_historical_model_decision_permission_note() -> None:
    payload = dashboard._analysis_decision_maker(
        {
            "decision_maker": {
                "status": "observation_only",
                "applied": False,
                "reason": (
                    "Production permission belongs to the authoritative fee-after return policy; "
                    "the legacy final decision-maker override is removed."
                ),
            }
        }
    )

    assert payload is not None
    assert payload["reason"] == (
        "生产交易许可由权威费后收益策略统一决定；旧版“最终交易员”强制覆盖权限"
        "已移除，本模型结果仅供观察。"
    )


def test_dashboard_api_normalizes_market_prefilter_expert_status() -> None:
    raw = {
        "fast_prefilter": {
            "skipped_llm": True,
            "reason": "短周期行情特征疑似缺失：1/5/20周期收益率和波动率都为0。",
        }
    }

    status = dashboard._analysis_pre_expert_skip(raw)

    assert status == {
        "skipped": True,
        "kind": "market_prefilter",
        "label": "行情预检未进入专家",
        "reason": "短周期行情特征疑似缺失：1/5/20周期收益率和波动率都为0。",
    }


def test_dashboard_api_normalizes_position_fast_scan_expert_status() -> None:
    status = dashboard._analysis_pre_expert_skip({"position_fast_scan": {"skipped_llm": True}})

    assert status["skipped"] is True
    assert status["kind"] == "position_fast_scan"
    assert status["label"] == "持仓快速扫描未进入专家"
    assert "强平仓" in status["reason"]


def test_rule_exit_marker_does_not_hide_actual_model_failure() -> None:
    status = dashboard._analysis_pre_expert_skip(
        {
            "analysis_idempotency": {"phase": "fast_risk_exit"},
            "expert_failures": [{"expert_name": "position_expert", "reason": "timeout"}],
        }
    )

    assert status["skipped"] is False


def test_dashboard_api_normalizes_position_fast_scan_phase_without_skip_flag() -> None:
    status = dashboard._analysis_pre_expert_skip(
        {
            "position_fast_scan": {
                "phase": "position_fast_scan",
                "reason": "持仓快速扫描未触发深度复盘。",
            }
        }
    )

    assert status["skipped"] is True
    assert status["kind"] == "position_fast_scan"
    assert status["label"] == "持仓快速扫描未进入专家"
    assert "未触发深度复盘" in status["reason"]


def test_dashboard_api_normalizes_market_ensemble_timeout_as_attempted() -> None:
    status = dashboard._analysis_pre_expert_skip(
        {
            "market_model_timeout": {
                "expert_coordination_started": True,
                "timeout_seconds": 58.0,
                "reason": "专家协作整体超过时间上限。",
            }
        }
    )

    assert status == {
        "skipped": False,
        "attempted": True,
        "timed_out": True,
        "kind": "ensemble_timeout",
        "label": "专家协作整体超时",
        "reason": "专家协作整体超过时间上限。",
    }


def test_analysis_timeout_and_keyless_experts_are_not_reported_as_uncalled() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    start = script.index("function analysisMissingExpertReason")
    end = script.index("function renderAnalysisPage", start)
    block = script[start:end]

    assert "ensembleTimedOut" in block
    assert "已进入本轮专家协作" in block
    assert "configuration_type === 'keyless_loopback'" in block
    assert block.index("ensembleTimedOut") < block.index("未配置 API Key")


def test_analysis_detail_renders_market_and_position_funding_contracts() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    market_start = script.index("function renderMarketFundingAnalysis")
    position_start = script.index("function renderPositionFundingAnalysis", market_start)
    detail_start = script.index("function renderAnalysisReasonModal", position_start)
    detail_end = script.index("function changeAnalysisPage", detail_start)

    market_block = script[market_start:position_start]
    position_block = script[position_start:detail_start]
    detail_block = script[detail_start:detail_end]
    assert "当前费率" in market_block
    assert "下一次结算" in market_block
    assert "做多预计资金费" in market_block
    assert "做空预计资金费" in market_block
    assert "资金费后净优势" in market_block
    assert "已结算资金费" in position_block
    assert "预计未来资金费" in position_block
    assert "当前生命周期净收益" in position_block
    assert "继续持仓预计净收益" in position_block
    assert "只读评估" in position_block
    assert "record.dynamic_exit_policy" in detail_block
    assert "record.direction_competition" in detail_block


def test_dashboard_status_uses_backend_market_expert_count() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    status_start = script.index("function updateAutoStatus")
    status_end = script.index("function setSettingsStatus", status_start)
    status_block = script[status_start:status_end]

    assert "stats?.expected_expert_count" in status_block
    assert "state.lastStats?.expected_expert_count" in status_block
    assert "DEFAULT_MARKET_EXPERT_COUNT" in status_block
    assert (
        "Array.isArray(state.aiExpertModels) ? state.aiExpertModels.length : 0" not in status_block
    )
    assert "市场专家 / 执行账户" in script
    assert "statusLabelEl.textContent" in status_block


def test_analysis_detail_uses_expected_cross_validation_denominator() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "crossSummary.expected ?? record.cross_requested" in script
    assert "expertRequestedCross" in script
    assert "automaticCross" in script


def test_analysis_weighted_score_explains_neutral_zero() -> None:
    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    score_start = script.index("function analysisWeightedScoreValue")
    score_end = script.index("function signedPctValueLabel", score_start)
    score_block = script[score_start:score_end]

    assert "function analysisWeightedScoreDisplay" in score_block
    assert "${formatted}（中性观望）" in score_block
    assert "不代表专家未调用" in score_block
    assert 'title="${escHtml(analysisWeightedScoreTitle(r))}"' in script
    assert "综合方向分：${escHtml(analysisWeightedScoreDisplay(record))}" in script
    assert "return expertCount > 0;" in score_block
    assert "return expertCount > 0 || expectedCount > 0;" not in score_block

    script = (PROJECT_ROOT / "web_dashboard/static/js/dashboard.js").read_text(encoding="utf-8")

    assert "crossSummary.expected ?? record.cross_requested" in script
    assert "专家请求 ${expertRequestedCross}" in script
    assert "自动核验 ${automaticCross}" in script
