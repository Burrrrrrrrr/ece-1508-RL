# Fitted models and experiment data

[Project setup](../../README.md) · [Maintained code](../../experiments/v3/) · [Results and figures](../../experiments/v3/report/) · [Checkpoint selections](results/locked.json)

The [results](results/) and [source](source/) folders contain all 207 files from the final Colab export, `HD_V3_results.zip`. The export occupies about 486 MiB unpacked. A normal Git clone includes the files. No Git LFS, separate download or GPU is needed to inspect them.

## Load a model and check its score

From the repository root, use the Python environment in the [setup guide](../../README.md#run-the-cpu-demo).

```bash
python artifacts/v3/inspect_run.py --method h --seed 11
python artifacts/v3/inspect_run.py --method j --seed 29
```

The first command loads H Masked PPO from [11_480.pt](results/weights/11_480.pt) on CPU. It then reads the recorded outcomes and recomputes the mean net return, average loss in the worst 2,500 requests and score. It compares these with the [per-seed table](results/analysis/by_seed.csv). It runs no simulation or training.

```text
Loaded h on CPU from 11_480.pt
50,000 stored returns | mean -62.04 bp | tail loss 576.09 bp | score -638.13 bp
Matches the per-seed table. No training or new simulation.
```

This checks **one fit**. The paper reports the average of five independently computed fit scores. To use a fitted network in a Python session launched from the repository root, call

```python
from artifacts.v3.inspect_run import load_policy

policy, batch = load_policy("h", 11)
print(batch)  # 480
```

## Choose the correct weights

Each [checkpoint](results/weights/) is a PyTorch dictionary containing the eight state dictionaries below. File names use `<seed>_<batch>.pt`, with three digits for the batch. Seeds 11, 29, 47, 71 and 97 each have 17 files from initialization (000) to batch 512 in steps of 32. Each variant has its own validation-selected batch in [locked.json](results/locked.json).

| Key | Fitted policy |
| --- | --- |
| `j` | J Hybrid PPO with convex sizing |
| `h` | H Masked PPO |
| `mc` | H Monte Carlo policy gradient with a value baseline |
| `ddqn` | H Double DQN |
| `sac` | H Discrete SAC |
| `qr` | H QR-DQN |
| `jh`, `hh` | J and H PPO trained with voluntary exit disabled |

## Find the data

| Location | Contents |
| --- | --- |
| [Protocol](results/protocol_v3.json) · [event log](results/events.jsonl) · [completion record](results/status.json) | Scenario seeds, batch allocation, column definitions, run progress and completion counts |
| [Preflight](results/preflight/) · [tuning](results/tuning/) | Hardware and solver checks, development grid, J parameter selection |
| [Training](results/training/) | Five CSV logs with 20,480 rows, plus one JSON summary per seed |
| [Validation](results/validation/) | 1,105 logged evaluations, checkpoint choices and checks |
| [Test](results/test/) · [test audits](results/test_audit/) | 25 paired blocks, each with an audit. The first 24 contain 2,048 requests each and the last contains 848. Of 50,000 simulated requests, 48,616 opened positions. |
| [Analysis](results/analysis/) · [plots](results/plots/) | Scores, paired comparisons, subgroups, ten training-run figures and their combined PDF |
| [Local checks](local_audit/) | Subsequent verification, parameter diagnostics and the additional behavior figure. Kept separate from the Colab run. |
| [Original source](source/) | The 21 source files written by the original Colab session. Use the [maintained implementation](../../experiments/v3/) for a new run. |

Each NPZ contains a `meta` matrix with one row per request. Use the pair `(block, lane)` to match outcomes. For example, `h_11` and `j_11` contain the two selected PPO policies for seed 11. The keys `hold`, `delta` and `fixed` contain shared benchmarks. Prefix `last_` indicates batch 512. The `je` and `he` series replay exit signals only and do not have independent weights.

```python
import numpy as np

with np.load("artifacts/v3/results/test/3500000.npz", allow_pickle=False) as block:
    print(block["meta"][0])
    print(block["h_11"][0], block["j_11"][0], block["hold"][0])
```

Outcome columns are net return (bp), trading cost (bp), turnover in lots, decisions, managed fills, voluntary exit, risk stop, rejections, peak margin fraction and trading minutes. Unfunded requests count as zero. The archived margin diagnostic uses opening and post-fill values. [Later code changes](../../experiments/v3/README.md#recorded-run-and-current-code) leave these recorded results intact.

The export includes simulated request identifiers, training seeds and outcomes. It omits raw tick-by-tick market paths, full action traces, optimizer state and replay buffers. The weights support inference. Exact mid-training continuation would require the missing runtime state. To reconstruct a compatible combined ZIP, run `python -m zipfile -c ../HD_V3_results.zip results source` from this directory.
