#!/bin/bash
# 修复不开仓和不盈利问题 - 一键部署脚本（服务器扁平布局：/data/bb/app 下直接是 services/ config/ 等）
# 用法: cd /data/bb/app && bash scripts/deploy-fix.sh
set -e

cd /data/bb/app

echo "=== 拉取最新代码（仅快进）==="
git pull --ff-only origin main
git log --oneline -1

echo "=== 验证改动（参数 + OKX 临时错误分类）==="
grep -n "okx_entry_post_only_fill_probability: float" config/settings.py
grep -nE "cooldown_seconds: int|coverage_target_seconds: int" services/trading_params.py
grep -nE "^EARLY_EXIT_OBSERVATION_MINUTES|^FUNDING_FAVORED_EARLY_EXIT_OBSERVATION_MINUTES" services/dynamic_exit_policy.py
echo "OKX 临时错误按 advisory 处理的匹配行数: $(grep -c "advisory for market scan" services/trading_service.py)"

echo "=== 重启交易服务 ==="
systemctl restart bb-paper-trading.service
sleep 20
systemctl is-active bb-paper-trading.service

echo "=== 最近日志 ==="
( tail -300 data/trading.log 2>/dev/null || journalctl -u bb-paper-trading.service -n 80 --no-pager ) \
  | grep -E "market_scan_after_normalize|tradable_candidates|entry_executed|market_analysis_pause_reason|okx" \
  | tail -15 || echo "等待下一轮信号..."
