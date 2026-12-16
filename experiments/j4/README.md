# J4 · Four new learners for the J track

[Read the report](report/README.md) · [Results notebook](J4_Experiment_Record.ipynb) · [All figures as PDF](report/J4_Figures.pdf) · [Original export](../../artifacts/j4/README.md) · [Project home](../../README.md)

The original [V3 experiment](../v3/README.md) compared J Hybrid PPO with five H methods. Here we hold the J action interface fixed and compare four new learning rules against those same five **J PPO weights**, one per seed. The run uses a fresh test allocation. Use the J4 PPO results for comparisons with these four learners.

## Review without training

1. Open the [report](report/README.md) to read the findings and see all 11 figures in GitHub.
2. Open [J4_Experiment_Record.ipynb](J4_Experiment_Record.ipynb) for the same record with embedded plots and CPU plotting code. The notebook includes the data behind each figure. No training ZIP is required.
3. Inspect [overall scores](../../artifacts/j4/results/analysis/overall.csv), [seed-level results](../../artifacts/j4/results/analysis/by_seed.csv), [intervals](../../artifacts/j4/results/analysis/primary.csv) and [exit replays](../../artifacts/j4/results/analysis/exit_contributions.csv). The [derived tables](report/tables/) add continuation-weighted controls, training windows, funded-account behavior, subgroup estimates and tail curves.

## Rebuild and verify

From the repository root, install [requirements.txt](../../requirements.txt) and run

```bash
python artifacts/j4/inspect_run.py
python experiments/j4/build_notebook.py --check
python experiments/j4/build_record.py
```

The first command checks the saved results on CPU. The second compares the trainer with the archived source and reference. The last command regenerates the tables, PNGs, figure PDF and results notebook. It reads the text of [the report](report/README.md) and embeds the figures. [aggregate.py](aggregate.py) works from recorded outcomes, including fractional tail observations for subgroup sizes not divisible by 20. [figures.py](figures.py) defines the charts.

## Train a new run

[Open the A100 notebook in Colab](https://colab.research.google.com/github/Burrrrrrrrr/ece-1508-RL/blob/main/experiments/j4/J_Track_Four_Learners_A100.ipynb) · [View its source](J_Track_Four_Learners_A100.ipynb)

The notebook opens with training disabled. Select an A100 runtime, set `RUN_TRAINING = True` in the first code cell and choose **Run all**. It contains the archived source and the PPO reference. It uses Colab compute and may install missing dependencies. The reference run took about 84 minutes on an A100 80 GB.

The training cell saves a restart point every 32 batches. Re-run that cell in the same runtime after an interruption. For a completely new run, use a new runtime. Save `HD_J4_results.zip` before discarding the session. The notebook requests downloads after each seed and on completion. If downloads are blocked, open Colab's Files panel at `/content/hd_j4_20261216/`.

## Code map

| Stage | Implementation |
|---|---|
| Frozen plan, preflight and final evaluation | [final.py](../../artifacts/j4/source/final.py) · [j_gate.py](../../artifacts/j4/source/j_gate.py) |
| Shared account, risk and sizing | [engine.py](../../artifacts/j4/source/engine.py) · [solver.py](../../artifacts/j4/source/solver.py) · [design.py](../../artifacts/j4/source/design.py) |
| Learner construction and MC + V | [j_agents.py](../../artifacts/j4/source/j_agents.py) · [learning.py](../../artifacts/j4/source/learning.py) |
| Hybrid SAC | [j_sac.py](../../artifacts/j4/source/j_sac.py) |
| Scalar and quantile MP-DQN | [j_mp.py](../../artifacts/j4/source/j_mp.py) |
| Episode collection and validation | [rollout.py](../../artifacts/j4/source/rollout.py) · [fit.py](../../artifacts/j4/source/fit.py) |
| Paired inference and bootstrap | [j_stats.py](../../artifacts/j4/source/j_stats.py) · [statistics_v3.py](../../artifacts/j4/source/statistics_v3.py) |

The two experiment directories are independent. The [maintained V3 code](../../src/README.md) and original V3 results remain unchanged.
