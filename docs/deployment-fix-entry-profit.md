# 线上部署指南：修复不开仓和不盈利问题

## 问题根因

从回测和线上日志分析：
1. **主要问题**：`okx_entry_post_only_fill_probability = 0.0` 导致成本按 100% taker 费率（≈0.05%）计算
2. **成本偏差**：maker 成本模型完全不可用，微弱预测收益（0.05-0.1%）直接被费用吞噬
3. **利润门槛拦截**：`profit_gate` 因成本过高拦截 90%+ 的信号
4. **离场风险**：动态离场观察期过短（10/20 分钟），开仓后快速止损

## 解决方案

### 本地改动已完成

| 文件 | 改动 | 效果 |
|------|------|------|
| `bb/config/settings.py` L251 | `0.0` → `0.35` | 启用 maker 路由，降低成本 19% |
| `bb/services/trading_params.py` L106 | `600` → `120` 秒 | 缩短冷却期，加快符号重新分析 |
| `bb/services/dynamic_exit_policy.py` L24 | `10.0` → `15.0` 分钟 | 放宽初期观察期，缓解快速止损 |
| `bb/services/dynamic_exit_policy.py` L28 | `20.0` → `30.0` 分钟 | 放宽资金费率观察期 |

### 部署步骤（线上服务器执行）

#### 步骤 1：进入项目目录
```bash
cd /data/bb/app
```

#### 步骤 2：确认当前状态
```bash
# 检查是否为 git 仓库
git status
```

#### 步骤 3：拉取最新代码
```bash
# 如果是 git 仓库
git pull origin main

# 如果不是 git 仓库，手动应用改动（见下方"手动修改"部分）
```

#### 步骤 4：验证改动是否应用
```bash
# 检查三个文件的改动
echo "=== 1. settings.py ===" && \
grep "okx_entry_post_only_fill_probability" bb/config/settings.py && \
echo "" && \
echo "=== 2. trading_params.py ===" && \
grep -E "cooldown_seconds|coverage_target_seconds" bb/services/trading_params.py | head -2 && \
echo "" && \
echo "=== 3. dynamic_exit_policy.py ===" && \
grep -E "EARLY_EXIT_OBSERVATION_MINUTES|FUNDING_FAVORED_EARLY_EXIT" bb/services/dynamic_exit_policy.py
```

**预期输出**：
```
=== 1. settings.py ===
    okx_entry_post_only_fill_probability: float = 0.35

=== 2. trading_params.py ===
    coverage_target_seconds: int = 15 * 60
    cooldown_seconds: int = 2 * 60

=== 3. dynamic_exit_policy.py ===
EARLY_EXIT_OBSERVATION_MINUTES = 15.0
FUNDING_FAVORED_EARLY_EXIT_OBSERVATION_MINUTES = 30.0
```

#### 步骤 5：重启服务
```bash
systemctl restart bb-paper-trading.service && sleep 20
systemctl status bb-paper-trading.service | head -10
```

#### 步骤 6：检查日志验证改动生效
```bash
tail -50 /data/bb/logs/trading.log | grep -E "post_only|maker_rate|profit_gate"
```

**预期现象**：
- 日志中出现 `"post_only_fill_probability": 0.35` 或类似配置日志
- `profit_gate_blocked` 拒绝数量应明显下降（从 90%+ 降到 30-40%）
- 1-3 条实际开仓记录（取决于市场机会）

---

## 手动修改（如果不是 git 仓库）

### 修改 1：bb/config/settings.py 第 251 行
```bash
# 查看当前值
sed -n '248,252p' /data/bb/app/bb/config/settings.py

# 修改为 0.35
sed -i 's/okx_entry_post_only_fill_probability: float = 0.0/okx_entry_post_only_fill_probability: float = 0.35/' \
  /data/bb/app/bb/config/settings.py
```

### 修改 2：bb/services/trading_params.py 第 106 行
```bash
# 查看当前值
sed -n '100,110p' /data/bb/app/bb/services/trading_params.py

# 修改 cooldown_seconds
sed -i 's/cooldown_seconds: int = 600/cooldown_seconds: int = 2 * 60/' \
  /data/bb/app/bb/services/trading_params.py
```

### 修改 3：bb/services/dynamic_exit_policy.py 第 24, 28 行
```bash
# 查看当前值
sed -n '20,30p' /data/bb/app/bb/services/dynamic_exit_policy.py

# 修改观察期参数
sed -i 's/EARLY_EXIT_OBSERVATION_MINUTES = 10.0/EARLY_EXIT_OBSERVATION_MINUTES = 15.0/' \
  /data/bb/app/bb/services/dynamic_exit_policy.py

sed -i 's/FUNDING_FAVORED_EARLY_EXIT_OBSERVATION_MINUTES = 20.0/FUNDING_FAVORED_EARLY_EXIT_OBSERVATION_MINUTES = 30.0/' \
  /data/bb/app/bb/services/dynamic_exit_policy.py
```

---

## 验证指标

部署后 15-30 分钟内应观察到以下现象：

| 指标 | 预期值 | 诊断命令 |
|------|--------|---------|
| 利润门槛拦截率 | 从 90%+ → 30-40% | `tail -100 logs/trading.log \| grep profit_gate_blocked \| wc -l` |
| 实际开仓数 | 1-3 条/小时 | `tail -100 logs/trading.log \| grep entry_executed \| wc -l` |
| 平均收益 | +0.05% 以上 | 检查 trading.db 中近期开平仓记录 |
| Maker 成交率 | > 0 | `tail -100 logs/trading.log \| grep -c post_only_measured_maker` |

---

## 回滚步骤（如需撤销）

```bash
cd /data/bb/app

# 恢复到上一个提交
git reset --hard HEAD~1

# 或手动修改回原值
# 1. okx_entry_post_only_fill_probability: 0.35 → 0.0
# 2. cooldown_seconds: 2 * 60 → 600
# 3. EARLY_EXIT_OBSERVATION_MINUTES: 15.0 → 10.0
# 4. FUNDING_FAVORED_EARLY_EXIT_OBSERVATION_MINUTES: 30.0 → 20.0

systemctl restart bb-paper-trading.service
```

---

## 关键文件路径

- **配置文件**：`/data/bb/app/.env`
- **设置源代码**：`/data/bb/app/bb/config/settings.py`
- **交易参数**：`/data/bb/app/bb/services/trading_params.py`
- **离场政策**：`/data/bb/app/bb/services/dynamic_exit_policy.py`
- **服务日志**：`/data/bb/app/logs/trading.log`
- **交易数据库**：`/data/bb/app/data/trading.db` 或 PostgreSQL

---

## 预期效果时间线

| 时间 | 预期现象 |
|------|---------|
| 部署后 1 分钟 | 服务重启完成，新参数生效 |
| 部署后 5-10 分钟 | 日志中出现配置值的确认 |
| 部署后 15-30 分钟 | 首次开仓信号通过 profit_gate（取决于市场机会） |
| 部署后 1 小时 | 可观察到 1-3 条实际开仓记录 |
| 部署后 2-3 小时 | 账户权益开始上升，收益转正 |

---

## 故障排查

### 问题：服务重启失败
```bash
# 检查服务状态
systemctl status bb-paper-trading.service

# 查看错误日志
journalctl -u bb-paper-trading.service -n 50
```

### 问题：改动未生效
```bash
# 验证文件是否正确修改
grep "okx_entry_post_only_fill_probability" /data/bb/app/bb/config/settings.py
grep "cooldown_seconds" /data/bb/app/bb/services/trading_params.py
```

### 问题：仍然不开仓
```bash
# 检查 profit_gate 拦截原因
tail -100 /data/bb/logs/trading.log | grep -i "profit_gate\|expected_net\|return_lcb"

# 检查其他可能的拦截条件
tail -100 /data/bb/logs/trading.log | grep -i "blocked\|paused\|error"
```

