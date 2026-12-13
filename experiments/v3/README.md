# Dynamic option hedging · V3

**[Read the full experiment report and all 11 plots](report/README.md)** · [Results notebook](V3_Experiment_Record.ipynb)

The report covers 50,000 shared simulated requests and five training seeds. All charts and tables are visible in the browser. The results notebook also contains the data tables needed to redraw them on a CPU. Neither option requires the original archive or a training run.

[Training notebook](Dynamic_Hedging_V3_Final.ipynb) · [Open the training notebook in Colab](https://colab.research.google.com/github/Burrrrrrrrr/ece-1508-RL/blob/main/experiments/v3/Dynamic_Hedging_V3_Final.ipynb)

This experiment compares six policies on the same simulated option portfolios. J Hybrid PPO chooses a voluntary exit or six controls for a convex sizing problem. Five H policies select legal trades from a menu. These are Masked Monte Carlo with a value baseline, Masked PPO, Double DQN, Discrete SAC and QR-DQN.

## Rebuild the original figures on CPU

Install the [project requirements](../../requirements.txt) and open the training notebook in Jupyter. It draws the ten figures from the original run. The [results notebook](V3_Experiment_Record.ipynb) adds an eleventh figure on behavior by seed.

1. Keep `RUN_TRAINING = False` and run all cells. A local clone includes both notebooks. In the absence of a local ZIP the training notebook reads the embedded tables from its neighbor.
2. To inspect a different run, set `RESULTS_ZIP` to the combined `HD_V3_results.zip`. In a standalone Colab session, upload the results notebook into the working directory or select the combined ZIP when prompted. Individual seed backups lack the final paired tables.
3. Inspect the ranking, paired intervals, exit comparisons, validation curves and learning diagnostics. The notebook prints a fresh output directory containing ten PNG files and a multi-page PDF.

This mode uses IPython, NumPy, pandas and Matplotlib. It reads 14 CSV tables and runs on CPU. The [experiment export](../../artifacts/v3/) includes the model weights, individual test outcomes and a CPU loader.

## Recorded run and current code

The [original source and figures](https://github.com/Burrrrrrrrr/ece-1508-RL/tree/d713dc4812186a7e1cf2c60c6fd85aa077ea6592/experiments/v3) document the A100 run. The report and results notebook preserve that run. Current code includes three subsequent changes, covered by [CPU tests](../../tests).

- Resumed test blocks must match the selected and last weights, evaluation code, protocol, block allocation and saved data. A change invalidates the cached block. Use a fresh output directory when changing a training configuration.
- Peak margin now covers the opening, post-fill positions and active minute checks through the first risk stop. The recorded run used only opening and post-fill snapshots for this diagnostic. Its minute-level stop checks were active.
- The audit now checks exported trading costs in basis points directly against independently reconstructed cash costs.

The archived scores have not been recomputed with this revision. Reviewing the embedded data redraws stored aggregates. A fresh A100 run generates new per-path records and performs the full numerical and statistical checks.

## Run a new experiment

In Colab, select an NVIDIA A100, set `RUN_TRAINING = True` and run all cells. The notebook writes the complete experiment into a fresh directory, so a Git clone and the old result archive are unnecessary.

For the command line, use an A100 environment with CUDA PyTorch, the driver and NVRTC, plus NumPy, SciPy, pandas, Matplotlib, CVXPY and Clarabel. From the repository root, run

```bash
cd experiments/v3
python -Bu final.py --train
```

Run in a clean folder for each independent experiment. The CLI uses the current directory for its outputs. To continue an interrupted fit, use the same code, protocol and working directory. In a live notebook kernel, rerun only the execution cell. Repeating setup creates a new directory. Save the seed exports and the final ZIP before a temporary runtime expires.

## What the comparison measures

The simulator samples openings across six families, eleven products, both directions, three strike structures and five horizons. It uses one-second delayed execution, five-minute management and minute-level risk checks. Fees, liquidity and margin are simulated. No brokerage connection or historical market files are used.

| Stage | Allocation or decision rule |
| --- | --- |
| Development | Four J learning-rate and gradient-clip pairs, two separate seeds, 64 batches per fit and 2,048 shared development requests |
| Training | Seeds 11, 29, 47, 71 and 97. Each fit uses 512 batches of 512 requests. Methods share requests within each seed. |
| Validation | 8,192 common requests every 32 batches. Initialization is diagnostic. The best trained score wins, then lower cost, then earlier checkpoint. |
| Final test | 50,000 new common requests after all choices are locked. Unfunded openings remain in the denominator with zero returns. |
| Inference | 5,000 paired resamples of test requests. Four planned comparisons test J and H PPO against HOLD and the integer Delta template. |

Returns are net of simulated costs, in basis points of initial equity. For each fit, the score is mean net return minus mean loss on its worst 5% of requests. Average those scores over the five fits. The paired intervals condition on those fitted policies.

HOLD and the integer Delta template lack the learned policies’ discretionary exit right. The Delta rule considers holding and four option-based, single-leg adjustments. Fixed wings protect short openings. Two additional PPO fits disable voluntary liquidation but allow position reductions. Two shadow accounts replay the corresponding full policy's exit signals without intervening trades. These checks help distinguish changes in holding time from changes in position size. They do not isolate the contribution of newly purchased protection.

## Source map

| Concern | Files |
| --- | --- |
| Experiment entry and schedule | [final.py](final.py), [design.py](design.py), [fit.py](fit.py) |
| Market, funding and actions | [market.py](market.py), [engine.py](engine.py), [rollout.py](rollout.py) |
| J convex sizing and reference checks | [solver.py](solver.py), [solver_check.py](solver_check.py) |
| Policy and value updates | [learning.py](learning.py), [learning_checks.py](learning_checks.py) |
| Accounting checks | [ledger.py](ledger.py), [fast_audit.py](fast_audit.py) |
| CUDA implementations | [cuda_solver.py](cuda_solver.py), [cuda_menu.py](cuda_menu.py), [cuda_execution.py](cuda_execution.py) |
| Hardware and numerical checks | [witness.py](witness.py), [pilot.py](pilot.py), [bench.py](bench.py) |
| Statistics and plots | [statistics_v3.py](statistics_v3.py), [plots_v3.py](plots_v3.py) |

Edit the Python modules first. Run `python build_notebook.py` to regenerate the notebook and `python build_notebook.py --check` to check for drift. These two commands need only Python's standard library.
