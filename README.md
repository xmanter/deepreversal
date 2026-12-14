# DeepReversal

A 股底部背离反转的**每日观察池**：收盘后增量更新行情，自动把股票分成
「底分型已出、等待收回顶分型」和「已收回顶分型」两组，并在网页上标注当日新加入的票。

![观察池页面](docs/screenshot.png)

## 项目介绍

这个项目不是自动交易策略，而是一个**选股 + 观察工具**。它解决的是：

- 哪些股票在下跌末端出现了**连续 MACD 底背离**；
- 哪些已经收出**底分型**，但还没有收回下跌途中的最后一个顶分型（待收回）；
- 哪些已经**首次收回顶分型**（已收回），进入 15 个交易日观察；
- 今天新进入两组的是哪些股票。

每天的流程是：**抓当天日线 → 计算结构/背离/分型 → 生成两组 → 网页查看**。
行情和计算结果全部落本地，重复打开页面不会重新请求数据源。

## 两组状态

| 组 | 条件 | 页面表现 |
|---|---|---|
| ① 待收回 | 连续底背离 + 底分型已确认 + 尚未收回最后一个 zigzag 顶分型 | 只画顶线，显示距顶线百分比、已等待天数 |
| ② 已收回 | 已首次收盘站上顶分型 | 画收回线，保留 **15 个交易日**观察 |
| 新加入 | 底分型确认日 = 最新交易日，或首次收回日 = 最新交易日 | 金色边框、名称旁「新」、详情页「今日新增」 |

「待收回」不设固定到期日，只要底分型结构没被跌破、顶分型还没收回，就一直保留；
一旦收回自动转入「已收回」，一旦跌破前低则从观察池移除。

## 策略口径

完整定义见 [docs/models/底部背离反转.md](docs/models/底部背离反转.md)。核心不是“跌得多”，
而是“价格创新低、MACD 柱不再创新低”的**连续背离**：

1. **数据**：新浪批量快照（当日 OHLCV）+ 腾讯 qfq 历史兜底；结构看最近 250 个交易日，
   最新低点必须在最近 60 个交易日内。除权日会用快照昨收与缓存收盘的比例重算历史，保持前复权连续。
2. **ATR zigzag**：反向 `max(1.8 × ATR, 3.5%)` 才确认一个摆动高/低点。
3. **下跌结构 H0**：最近一年里找最近的局部高点，要求 H0 之后摆动高点、低点依次下移；
   至少 2 个更低高点、2 个更低低点。
4. **连续底背离**：价格 LL，而低点前后 **±2 个交易日**内的 `HIST = DIF - DEA`
   最小值抬高；从最新一次往前数，默认至少 **2 次**。取点有两种口径：

   - `swing`（默认）：只在 ATR zigzag 摆动低点之间比较；
   - `macd_hybrid`：最后一段用 zigzag 低点确认，之前各段直接在 MACD 柱上找低点，
     跳过不构成背离的点。能补回“非摆动低点的 MACD 低点”，也不会被中继反弹的
     假 swing low 打断链条（例如 000792 在 2026-10-30 的 21.45）。

   两条判定取并集，`macd_hybrid` 不会比 `swing` 少信号；实测 3 年信号数
   1562 → 3866，新增部分的 20 日破前低率 15.1%，略优于旧口径的 18.5%。
5. **底分型**：缠论包含关系合并后的底分型，右侧 K 线出现才确认。
6. **上一个顶分型**：取背离低点之前**最后一个 zigzag 摆动高点**，不是末端小反抽；
   收盘首次站上它才算收回。
7. **观察期**：已收回收回后保留 15 个交易日；同一股票再次出信号不重复，但顺延到期日。

## 快速开始

### 1. 环境

推荐 conda：

```bash
conda env create -f environment.yml
conda activate stock_reversal
```

或者 pip：

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 每日更新

```bash
# 抓行情 + 重算两组；首次会自动补缺失历史
python daily_reversal.py --workers 8              # swing 口径
python daily_reversal.py --divergence-mode macd_hybrid   # 混合口径

# 只重算，不联网
python daily_reversal.py --no-update

# 只跑单次当前信号（旧入口）
python scan_reversal.py scan
```

输出：

```text
data/reversal/daily/<code>.pkl      # 本地日线缓存
out/reversal/<交易日>/groups.json    # 两组完整数据
out/reversal/<交易日>/pending.csv
out/reversal/<交易日>/triggered.csv
out/reversal/<交易日>/groups.md
out/reversal/latest -> <交易日>       # 网页读取的稳定入口
```

### 数据保留与补数

- `data/reversal/daily/<code>.pkl` 每只股票**最多保留最近 260 根 K 线**；
  增量合并后自动 `tail(260)`，超出的最早数据直接裁掉。
- 每天先用**上证指数（000001.SH）**判断今天有没有新 K 线：一次请求即可，
  不逐只检查 5000 多只股票，避免无谓请求和限流。
- 标准 1 天增量只发 **11 次请求**：1 次指数 + 10 次新浪批量快照（每批约 600 只）。
  不再逐只请求 5000 多次，也不碰东方财富的个股 K 线接口。
- 快照是不复权价；如果某只股票的快照昨收与缓存最后收盘不一致，说明遇到除权/复权因子变化，
  程序会把该股票的历史 OHLC 按比例缩放到快照昨收，再追加当天，避免价格断层。
- `out/reversal/state.json` 记录最后一次成功更新的市场日期：
  - 指数最后日期 ≤ `last_success_date`：跳过行情更新；
  - 指数最后日期 > `last_success_date` 且只差 1 个交易日：走快照增量；
  - 差多个交易日时，Sina 快照只有当天一根，程序会保留旧数据，等待历史补数；
    不会为了补缺口逐只打 5000 次接口。
- 服务器重启由 `reversal-catchup.service` 在开机后检查一次。
- 回测用的 `data/reversal_3y` 是单独的 3 年数据目录，不受 260 根裁剪影响。

### 3. 打开网页

```bash
python web_reversal/server.py --port 8765
# 浏览器打开 http://127.0.0.1:8765
```

页面支持：

- 侧栏 **全部 / 待收回 / 已收回** 切换，按代码/名称搜索；
- 上一只 / 下一只（← →）；
- 60 / 120 / 180 根日 K 切换；
- K 线、成交量、MACD、MA5/10/20；
- H0、摆动点、连续背离、底分型、顶分型、收回线标注；
- 十字线、tooltip、KLineCharts 自带的滚轮缩放和拖拽平移；
- 侧栏直接解释两组含义：**待收回 = 底分型已确认、等收盘站上顶线**，
  **已收回 = 已站上顶线、观察 15 个交易日**；
- 页面每分钟检查一次 `/api/health`，发现数据日期/生成时间变化后自动重载列表和当前股票，
  已打开的标签页不需要手动刷新；
- 个股详情里直接展示：
  - **笔**：ATR zigzag 摆动点连线（金色虚线）；
  - **底分型**：底分型标记 + 确认日竖线；
  - **入选逻辑**：下跌结构 → 连续背离 → 底分型 → 顶分型 → 收回 → 中枢/力度的逐条检查；
  - **中枢/力度**：中枢个数、前后两笔 MACD 面积、背驰判断。

`web_reversal/server.py` 只读 `out/reversal/latest/groups.json`，文件更新后 API 会自动重载，
不需要重启。KLineCharts 使用本地 vendor 文件，不依赖 CDN。

### RSS 订阅

服务同时提供：

```text
http://<你的域名或IP>:8765/feed.xml
```

页面标题右侧的 **RSS 订阅** 按钮就是入口。RSS 每天推送 **new_today** 的票：待收回会写“底分型已确认、还差多少站上顶线”，
已收回会写“首次收回日、观察第几天”。如果当天没有新增，会推送一条更新摘要
（当前两组数量），不会空 feed。

在 Cloudflare Tunnel 后面时，RSS 里的链接会优先使用 `X-Forwarded-Proto` / `Host`；
也可以显式指定公网地址：

```bash
DEEPREVERSAL_PUBLIC_URL=https://your.domain.com   python web_reversal/server.py --port 8765
```

或者：

```bash
python web_reversal/server.py --port 8765 --public-url https://your.domain.com
```

### 4. 每日收盘后自动跑

Linux/systemd 示例（按自己的路径和用户改）：

```ini
# /etc/systemd/system/deepreversal-daily.service
[Unit]
Description=DeepReversal daily watchlist
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=ubuntu
WorkingDirectory=/home/ubuntu/apps/deepreversal
Environment=TZ=Asia/Shanghai
ExecStart=/home/ubuntu/apps/deepreversal/.venv/bin/python daily_reversal.py \
  --workers 8 --wait-minutes 15
TimeoutStartSec=1800
```

```ini
# /etc/systemd/system/deepreversal-daily.timer
[Unit]
Description=Run DeepReversal after A-share close

[Timer]
OnCalendar=Mon..Fri 09:30:00 UTC   # 17:30 CST
Persistent=true
RandomizedDelaySec=60

[Install]
WantedBy=timers.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now deepreversal-daily.timer
```

开机补数服务（可选但推荐）：

```ini
# /etc/systemd/system/deepreversal-catchup.service
[Unit]
Description=DeepReversal catch-up missed K-lines on boot
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=ubuntu
WorkingDirectory=/home/ubuntu/apps/deepreversal
Environment=TZ=Asia/Shanghai
ExecStart=/home/ubuntu/apps/deepreversal/.venv/bin/python daily_reversal.py \
  --workers 8 --wait-minutes 0
TimeoutStartSec=1800

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now deepreversal-catchup.service
```

每日任务先查上证指数：确认当天有新 K 线后，才用新浪批量快照补当天；
周末、节假日或数据未发布时直接跳过。正常更新约 11 次请求，不逐只请求历史。

## 项目结构

```text
daily_reversal.py          每日增量更新 + 两组输出
scan_reversal.py           单次扫描入口（当前信号/诊断/报告）
web_reversal/              本地查看器（stdlib server + KLineCharts）
  server.py                /api/groups、/api/stock/<code>、/feed.xml
  static/                  分组页面、KLineCharts vendor
src/
  reversal.py              ATR zigzag、下跌结构、连续背离、分型、信号
  zhongshu.py              简化缠论：中枢 + MACD 面积力度背驰
  reversal_data.py         新浪批量快照 + 腾讯 qfq 兜底 + 本地缓存/增量
  structure.py             缠论包含合并 / 分型
  watchlist.py             待收回 / 已收回 分组
  reversal_chart.py        Pillow 静态图
tests/test_reversal.py     核心口径测试
docs/models/底部背离反转.md 权威策略定义
```

## 事件研究：A（底分型）vs B（收回顶分型）

用 3 年 A 股数据把“底分型确认、尚未收回”（A）和“收回顶分型”（B）分开统计：

| 组 | 样本 | 20 日均值 | 相对同日全市场 |
|---|---:|---:|---:|
| A 待收回 | 44,634 | +1.78% | **+0.90%** |
| A + 中枢/力度 | 20,280 | +2.65% | **+1.64%** |
| B 已收回 | 3,847 | +2.03% | **-1.01%** |

结论：**买点 A 才有超额，B 是事后确认**；等收回顶分型时，超额已经消失。
中枢 + MACD 面积力度（`zhongshu_filter`）能进一步提高 A 的质量。

```bash
python backtest_events.py --workers 8      # A / B 事件
python test_zhongshu_filter.py --workers 8     # 中枢+力度过滤
```

## 回测与验证（可选）

这些脚本只用于研究，不参与每日更新：

```bash
# 观察池 size：3 年每日数量
python backtest_watchlist.py --fetch --workers 8   # 首次下 5 年数据
python backtest_watchlist.py --workers 8

# 回踩顶分型买入：5 日限价单、止损前低、30 日 / 1:1.5
python backtest_pullback.py --max-hold 30 --reward-ratio 1.5

# 随机 3 胜 3 负复盘图
python review_pullback_samples.py

# MACD(close) vs MACD(log(close)) 对比
python backtest_watchlist.py --macd-log --workers 8 --out out/watchlist_backtest_log
python backtest_pullback.py --signals out/watchlist_backtest_log/watchlist_signals.csv \
  --out out/pullback_backtest_log_30_10 --max-hold 30 --reward-ratio 1.0
python compare_macd_log.py
```

最近一次（2023-11-27 ~ 2026-11-27）的结果：

- 观察池 size：均值 32.0、中位 15、P90 81、最高 204（2024-10-08）、当前 24；
- 30 日 / 1:1 回踩买入：胜率 52.5%，平均 +0.09R；
- 30 日 / 1:1.5：胜率 46.7%，平均 +0.10R；
- MACD(log close) 相对 close：胜率 +0.26pp、平均 R +0.009，统计上不显著。

## 数据与限制

- 数据源：新浪 `hq.sinajs.cn` 批量快照为主；指数和 qfq 历史用腾讯接口。
  日更默认不访问东方财富；只有显式 `--refresh-universe` 才刷新股票列表。
- 多日停机时，Sina 快照只能补当天，无法自动补齐中间缺失的历史 K 线；需要单独的历史补数。
- 接口不保证长期稳定；程序不会为了补数据而无限重试或高频请求。
- 本地缓存只保存日线，不保存分钟数据；节假日/停牌日没有 K 线。
- 回测用当前仍上市的股票，未纳入已退市/历史 ST，存在幸存者偏差。
- 回测未计交易成本、印花税、滑点；胜率/平均 R 都是毛值。
- 这是选股与观察工具，不构成投资建议。任何信号都要人工复核量能、板块、公告和基本面。

## 第三方

KLineCharts 10.1.1，Apache-2.0；UMD 文件和许可证在
`web_reversal/static/vendor/`。
