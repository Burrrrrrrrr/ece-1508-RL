# J4 model weights and simulation records

[Results with 11 figures](../../experiments/j4/report/README.md) · [Experiment notebook](../../experiments/j4/J4_Experiment_Record.ipynb) · [Reproduction guide](../../experiments/j4/README.md)

The [results](results/) and [source](source/) directories reproduce all **195 files** in the final Colab export, `HD_J4_results.zip`. They occupy about 336 MiB in a checkout. All market data are simulated. The five per-seed ZIP backups duplicate the run and are unnecessary here.

## Check the recorded run on CPU

From the repository root with the [project dependencies](../../requirements.txt) installed, run

```bash
python artifacts/j4/inspect_run.py
python artifacts/j4/inspect_run.py --method jsac --seed 11
```

The [reader](inspect_run.py) verifies the training and validation grids, reconstructs all 20 checkpoint choices and loads the 340 new model states plus five frozen PPO states. It reads the stored outcomes, checks request identities and recalculates mean net return, tail loss, score, cost, exit rate and minutes for each fit. No training or simulation is needed. The optional arguments print one selected fit after the same audit.

## File guide

| Files | Contents |
|---|---|
| [Protocol](results/protocol_v3.json) · [locked selections](results/locked.json) | `J4-20261216-V3.1`, environment assumptions, frozen PPO choices, seed allocations and selected checkpoints. The protocol filename follows V3. |
| [Progress log](results/events.jsonl) · [completion](results/status.json) | Timestamps, benchmarks, batch updates, checkpoint choices, test progress and final ranking. |
| [Preflight](results/preflight/) | Independent solver examples, GPU cross-checks and learner probes. |
| [Training](results/training/) | 10,240 rows across four learners, five seeds and 512 batches. CSVs include step norms, control statistics, reward thresholds and matching HOLD references. Each JSON records the accounting checks. |
| [Validation](results/validation/) | 595 rows. Seven methods including three repeated benchmark series at 17 checkpoints for each seed. Batch zero is ineligible. Per-seed JSON files include the chosen batches. |
| [Weights](results/weights/) · [frozen reference](source/reference.pt) | Each of 85 files contains four state dictionaries. The separate reference stores five original J PPO models under `weights`. |
| [Test paths](results/test/) · [audit records](results/test_audit/) | 25 paired NPZ blocks and 25 corresponding JSON records with the evaluation ID, counts, checks and block digest. Blocks 4500000–4500023 each have 2,048 rows and block 4500024 retains 848. |
| [Summary](results/analysis/summary.json) · [overall](results/analysis/overall.csv) · [individual fits](results/analysis/by_seed.csv) | Full-precision estimates per method, per fit, for policy replays and final checkpoints. |
| [Primary contrasts](results/analysis/primary.csv) · [other comparisons](results/analysis/comparisons.csv) · [exit replays](results/analysis/exit_contributions.csv) | New learners against PPO with paired intervals, descriptive comparisons against controls and final checkpoints, and full policies minus their exit replays. |
| [Archived source](source/) | Exact 24 training, simulation and analysis modules, plus the frozen PPO reference. The [J4 guide](../../experiments/j4/README.md) maps the code. |

## Follow one policy from weights to test returns

The snapshot filename is `<seed>_<batch:03d>.pt`. For seed 11, SAC selected batch 32. Read `jsac` from [11_032.pt](results/weights/11_032.pt) and match it with `jsac_11` in every NPZ. The exit-only replay is `jsace_11` and the last trained model is `last_jsac_11`. For PPO use `reference.pt → weights → "11"` and read `j_11`.

| Key | Policy |
|---|---|
| `j` | Frozen V3 Hybrid PPO |
| `jsac` | Hybrid SAC |
| `jmp` | MP-DQN with Double Q |
| `jqr` | Quantile MP-DQN |
| `jmc` | Hybrid Monte Carlo policy gradient with a value baseline |
| `hold`, `delta`, `fixed` | HOLD, integer Delta template and fixed wings, one outcome each |

Each NPZ includes `meta` and 73 arrays of policy or benchmark outcomes. The key `(block, lane)` identifies a shared request. Use the schema in `spec.meta` and `spec.columns` from the [protocol](results/protocol_v3.json). The arrays record net return and cost in bp, turnover, decision and non-exit fill counts, exit and risk-stop flags, rejections, peak margin relative to capital and trading minutes. Divide all-request counts by 50,000, including 1,328 unfilled requests. The [behavior table](../../experiments/j4/report/tables/behavior.csv) explicitly conditions on 48,672 openings instead.

The export contains request outcomes and batch logs. Full intraday tapes, every individual decision, optimizer states and replay buffers were not retained. The A100 notebook can generate a new run. To continue an interrupted run, keep its original Colab runtime alive.
