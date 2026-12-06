# ECE 1508 RL: Dynamic Option Hedging

This project studies how to manage long and short straddles and strangles on Chinese ETF and stock index options. Once the initial call and put positions are open, the strategy can hold, hedge with options, reduce exposure, or exit. The research question is where reinforcement learning should enter that decision. J learns risk targets and then sizes trades. H sizes a menu of trades and then learns which one to choose. Both use the same historical quotes, execution rules, and account ledger.

## How J and H make a decision

| | J: learn the risk targets | H: choose a trade from a menu |
| --- | --- | --- |
| Policy output | One hybrid PPO policy chooses whether to exit or continue. On continuation, it supplies six controls: target Delta, Gamma, and Vega, intervention strength, stress-loss weight, and margin weight. | The policy selects one feasible candidate. Choices include holding, adjusting directional exposure, buying protection on one or both sides, reducing a position, and exiting. |
| Convex sizing | Given the controls, a joint convex program sizes trades across eligible contracts. CVXPY and Clarabel solve the continuous problem. The planner then tests integer-lot alternatives against the ledger. | For each structure that needs sizing, a one-dimensional convex problem sets its continuous quantity. The menu builder tests nearby integer quantities and previews costs and funding before the policy sees the candidate. |
| Learning | PPO updates the exit and continuation decisions from complete episodes, using terminal net returns and a tail-loss penalty. | Five learners share the menu: masked Monte Carlo policy gradient with a value baseline, masked PPO, masked Double DQN, discrete SAC, and masked QR-DQN. |

For example, if the market rises against a short call, J can request a lower Delta target and let the optimizer work out which contracts to trade. H can compare a priced call-protection trade with reducing the short call or holding the position.

## Code map

| If you want to understand... | Start here |
| --- | --- |
| How a decision becomes an order, a fill, and a change in cash or margin | [Historical execution and ledger](hedging/core/README.md) |
| How market observations are built from prices, realized variance, IV, Greeks, the volatility surface, and the order book | [Feature modules](hedging/features/) |
| How J turns six controls into integer orders and learns from replay | [Trade planning](hedging/j/planning.py), [continuous optimizer](hedging/j/continuous.py), [PPO learner](hedging/j/learner.py) |
| How H builds its menu and trains a policy to choose from it | [Candidate menu](hedging/h/menu.py), [episode collection](hedging/h/historical.py), [five learners](hedging/h/learning.py) |
| How the controlled experiments and matched-path scoring work | [Paired benchmark](hedging/benchmarks/paired/), [protection experiment](hedging/benchmarks/protection.py), [scoring](hedging/evaluation.py) |

## Installation

Use Python 3.11 or later. The project code has been checked with Python 3.12. From the repository root, run:

```sh
python -m pip install -e .
python -m hedging --help
python -m hedging.j --help
python -m hedging.h --help
```

## Run the simulated benchmarks

The paired experiment compares J, H, HOLD, and a minimum-absolute-Delta hedge on the same 10,000 simulated paths. Every method starts with the same short straddle and can adjust its option wings at two decision times before settlement. This benchmark uses a two-control Gaussian PPO policy for J and a masked categorical PPO policy for H. The full historical architectures are described above. The [experiment protocol](hedging/benchmarks/paired/protocol.json) specifies capital, costs, position limits, and seeds.

```sh
python -m hedging paired-train out/weights --seed 11
python -m hedging paired-evaluate out/paired --checkpoint out/weights/learned_seed11.npz
python -m hedging paired-audit out/paired
```

Training writes the checkpoint used by the second command. Evaluation produces per-path results and a ranking. The audit reconstructs positions, costs, and returns and writes its checks to `out/paired/audit.json`.

A separate simulated protection experiment compares the five H learners:

```sh
python -m hedging protection-experiment out/protection
```

## Run a historical replay

Historical replay starts at the handoff from the opening order to the hedging policy. At each decision, the policy sees the current account and market information available by that timestamp. Order previews use a copy of the account. Confirmed fills update the live ledger. At the scoring time, remaining positions require a liquidation reference.

The historical examples use three inputs from the local research delivery. Copy them into `hedging/core/examples/` before running the commands below.

| Input file | Contents |
| --- | --- |
| `historical_frames.jsonl.gz` | Thirteen historical handoff snapshots with holdings, cash, margin, quotes, and risk inputs. |
| `588080_20240314_events.jsonl.gz` | Quote updates, risk checks, decision times, and exit and scoring events for one trading day. |
| `588080_20240314_market_frames.jsonl.gz` | Market and risk inputs for 13 of the 38 scheduled decision opportunities on that path. The event stream retains all 38. |

**Preview a J trade plan** using the six example controls and the engineering scales calibrated for the snapshot set:

```sh
python -m hedging.j plan hedging/core/examples/historical_frames.jsonl.gz --index 0 --scales examples/j_engineering_scales.json --controls 0 0 0 0.5 0.25 0.1
```

**Preview H on the same snapshot** using HOLD and example scale values:

```sh
python -m hedging.h --frames hedging/core/examples/historical_frames.jsonl.gz --index 0 --delta-reference 0.074904 --cost-scale 0.000079988 --hold
```

To evaluate a learned H policy, replace `--hold` with `--policy PATH` and use scales fixed from the training window. The CLI can derive those scales from eligible training handoffs using `--calibration-frames` and `--calibration-cutoff` in place of the two numeric scale arguments.

**Load one complete H episode** by matching the initial account, event stream, and decision inputs to the same request:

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

Call `source.rollout(controller, learner)` to run that account to settlement. For H training, [train_historical](hedging/h/archive.py) takes eligible requests, their sampling weights, and a training cutoff. For J, [replay_episode](hedging/j/runtime.py) runs one path, and [train_historical](hedging/j/training.py) collects complete batches alongside a HOLD replay from each matching initial account.

For additional historical dates, supply the corresponding quotes, contract terms, risk inputs, and funding references. Historical J scales are in [j_f1_scales.json](examples/j_f1_scales.json). Reproducing M3 observations requires the dated feature panels. The separate local source archive, `reference/historical_pipelines.zip`, contains the upstream cleaning, sampling, contract selection, and entry scripts.

## Score matched terminal returns

Run `python -m hedging score returns.csv` to compare methods on an existing set of completed paths. The CSV requires `request_id`, `method`, and `net_return`, with an optional `weight`. Record each net return as a fraction of initial capital after costs. For example, `0.002` means 20 basis points. Each method must cover the same request IDs with the same weights. Include the random stream ID in the request ID when scoring repeated draws.

| Metric | Definition | Preferred value |
| --- | --- | --- |
| Mean net return | Weighted average terminal net return in basis points. | Higher |
| 95% loss CVaR | Negative of the average return in the worst 5% of each method's weighted outcomes. | Lower |
| Composite score | Mean net return minus 95% loss CVaR, both in basis points. | Higher |
