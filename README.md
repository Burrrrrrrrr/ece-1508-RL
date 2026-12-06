# ece-1508-RL
rl

# Option Hedging

中国 ETF 与股指期权双买、双卖组合的动态对冲代码。两条路线共享报价、账户、成交与终点计分。J 先给出风险目标，再联合计算各合约的交易数量。H 先为可用结构计算数量和资金需求，再从通过审核的候选中选择。

## 从哪里读

| 目录 | 内容 | 建议入口 |
| --- | --- | --- |
| `hedging/core/` | 决策快照、历史费用与保证金、现金与持仓、逐腿下单、延迟成交、风险接管、统一退出 | `frames.py` → `execution.py` → `replay.py` |
| `hedging/features/` | 当时可见的标的价格、RV、逐合约 IV/Greeks、到期曲面、盘口、流动性及 M0–M3 编码 | `greeks.py`、`surface.py`、`encoding.py` |
| `hedging/j/` | 退出或继续的混合 PPO、继续分支六维控制、CVXPY/Clarabel 连续求解、整数定量和逐笔资金审核、完整 episode 的 MC 目标与尾部阈值更新 | `runtime.py` → `planning.py` → `learner.py` |
| `hedging/h/` | 合法结构与预算、候选定量、动作掩码、五种学习器、历史账户决策与 episode 收集 | `menu.py` → `historical.py` → `learning.py` |
| `hedging/benchmarks/` | 英文报告里两个受控模拟市场。含政策、训练、评价和对照策略 | `paired/` 为四方比较，`protection.py` 为 H 五算法实验 |
| `hedging/evaluation.py` | 按同一组请求和权重比较终端净收益，计算 95% CVaR 和综合评分 | `compare_csv` |

## 两种决策流程

**J** 的历史策略先决定是否完整退出。继续时，高斯策略输出 Delta、Gamma、Vega 目标和三个成本／风险控制量。优化器用同一时点的合约、持仓、费用和资金求出连续手数，经整数规划与隔离账户审核后提交订单。主动退出走仅平仓分支。完整 episode 的最终净收益进入 PPO 和 CVaR 的更新。

**H** 支持 HOLD、方向调整、单翼或双翼保护、辅助仓减仓、核心双腿或单腿减仓以及完整退出。候选保留合约、方向、整数数量、预算和审核结果。策略只能选当时可行的候选。五种学习器为 Masked Monte Carlo policy gradient + V、Masked PPO、Masked Double DQN、Discrete SAC、Masked QR-DQN。

**报告对应关系。** 四方模拟对照使用 `benchmarks/paired` 下的双控制量 Gaussian PPO（J）和 Masked categorical PPO（H），两次决策，最后统一平仓。五算法原始保护实验使用 `protection.py`。完整历史 J 使用六维控制与 Clarabel。历史 H 的候选和学习代码位于 `h/`，其历史表现须在相同账户上另行评价。

## 环境与入口

使用 Python 3.12，在项目目录运行：

```sh
python -m pip install -e .
python -m compileall -q hedging
python -m hedging --help
python -m hedging.j --help
python -m hedging.h --help
```

导入包或查看帮助均不启动训练。以下是按需使用的入口。

- **J 单快照定量** — `python -m hedging.j plan hedging/core/examples/historical_frames.jsonl.gz --index 0 --scales examples/j_engineering_scales.json --controls 0 0 0 0.5 0.25 0.1`。文件中是原 13 个时点的工程尺度，命令里的六个数是示例控制指令。
- **H 单快照决策** — `python -m hedging.h --frames hedging/core/examples/historical_frames.jsonl.gz --index 0 --delta-reference 0.074904 --cost-scale 0.000079988 --hold`。此例显式选择持有，两个尺度只用于演示命令。传入正式 H 训练窗口确定的尺度，并用 `--policy` 指向 H 权重，即可查看该策略选择的订单。
- **H 尺度登记** — 成熟训练账户的初始快照可通过 `--calibration-frames` 与 `--calibration-cutoff` 传入，代替两个手工尺度。评价用固定尺度。
- **四方模拟对照** — 先用 `python -m hedging paired-train out/weights` 生成权重，再运行 `python -m hedging paired-evaluate out/paired --checkpoint out/weights/learned_seed11.npz`。交易成本、资金、样本和随机种子见 `hedging/benchmarks/paired/protocol.json`。
- **五算法原始保护实验** — `python -m hedging protection-experiment out/protection` 包含训练和评价。
- **比较已有账户结果** — `python -m hedging score returns.csv`。输入列为 `request_id,method,net_return`，可加 `weight`。`net_return` 是已经计入所有成交费用的终端净收益除以初始资本。重复回放要用包含随机流编号的路径 ID。

## 历史数据与计分

`hedging/core/examples/` 是历史回放样例的读取目录。运行下方对应命令时，请从本地交付包复制三个 .jsonl.gz 输入文件至该目录。扩展到其他日期时，需要接入对应产品、合约和时点的行情、风险和资金参考。市场输入按可见时间读取。预演使用账户副本，成交确认后才更新当前策略的现金和仓位。终端有残仓时保留参考估值状态。

例如，以下调用只装配 H 的一个历史请求。账户来自初始交接文件；后续市场快照提供合约与风险输入。该样例有 38 个管理时点，其中 13 个具备已装配的风险快照。缺输入时沿用共享回放的等待和风控逻辑。

```python
from pathlib import Path
from hedging.h.archive import HistoricalEpisodeSource

sample = Path("hedging/core/examples")
source = HistoricalEpisodeSource.from_files(
    sample / "588080_20240314_market_frames.jsonl.gz",
    sample / "588080_20240314_events.jsonl.gz",
    initial_frame_file=sample / "historical_frames.jsonl.gz",
    request_id="HDREQ1:train:588080:H00:20240314:00011",
    initial_asof="2024-03-14T10:14:02+08:00",
)
```

给定 H 控制器和策略，`source.rollout(...)` 从该交接账户记账至终点。`hedging.h.train_historical` 接受已成熟请求、权重、训练截止日与预算；J 的完整回放与账本收集入口在 `hedging.j.runtime.replay_episode`。

同一请求接 J 时，`hedging.data.events_with_frames(event_file, frame_file)` 按请求和时间把市场快照接到原事件流，保留全部缺输入时点。`examples/j_f1_scales.json` 保存原 F1 注册表的产品尺度与可用状态。`HeadwiseLearner.restore(path)` 可加载已有历史 J 权重，`HeadwiseLearner.fresh(profile="M3")` 可建立新的初始化。复现原 M3 观测需要相应日期的历史特征面板；原历史权重和全量行情由调用方提供。

`hedging.j.training.train_historical` 接受已排好的成熟请求批次和训练截止时刻。每批采集期间冻结策略，并从同一初始快照独立回放 HOLD。完成整批并取得终端收益后，才进行 critic 初始化或 PPO 更新。历史原始训练排程及抽样器保存在源码归档里。

评分单位是初始本金的基点（1 bp = 0.01%）。尾部亏损取最差 5% 权重的平均净收益并反号。综合评分等于平均净收益减去尾部亏损。每个策略用自己的收益分布计算尾部，比较时保留同一批请求。

## 原研究流水线

本地源码交付包另附 `reference/historical_pipelines.zip`，包含早期数据清洗、请求抽样、因果选腿与入场等脚本。
