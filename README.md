# Dynamic option hedging with reinforcement learning

**ECE 1508 · Fall 2026**　[Interactive demo](https://burrrrrrrrr.github.io/ece-1508-RL/) · [V3 results and 11 figures](experiments/v3/report/README.md) · [Source guide](src/README.md) · [V3 models and data](artifacts/v3/README.md)

**J4 · Four new J learners**　[Report and 11 figures](experiments/j4/report/README.md) · [Results notebook](experiments/j4/J4_Experiment_Record.ipynb) · [Figures PDF](experiments/j4/report/J4_Figures.pdf) · [Models and test data](artifacts/j4/README.md)

Can a policy reduce the worst losses on an option portfolio after paying for trades? We compare two designs on the same simulated paths. **J** chooses whether to exit and sets six controls for a convex optimizer. **H** chooses among 16 portfolio adjustments after the simulator masks infeasible trades. The six V3 learners share the same execution rules.

The [J4 experiment](experiments/j4/README.md) compares Hybrid SAC, MP-DQN, Quantile MP-DQN and Hybrid MC + V with the five frozen J Hybrid PPO fits from V3. All five policies face the same 50,000 new simulated requests. Use J4's own PPO scores for comparisons within this study.

[Find a file](#where-to-start) · [Code](#where-the-code-lives) · [Data](#where-the-data-lives) · [Setup](#run-the-cpu-demo) · [Check a model](#check-a-fitted-policy) · [Tests and training](#verify-or-retrain)

## Repository layout

```text
ece-1508-RL/
├── demo.py                  One decision on a simulated short straddle
├── requirements.txt         Python dependencies
├── src/                     Maintained simulator, policies, solver and evaluation
├── experiments/j4/          J4 results notebook, A100 trainer and plotting code
│   └── report/              Report, 11 figures, PDF and derived tables
├── artifacts/j4/            Original J4 source, weights, logs, outcomes and CPU checks
├── experiments/v3/          Two notebooks, their builder and the run protocol
│   └── report/              Experiment report and 11 figures
├── artifacts/v3/            Saved run and CPU model loader
│   ├── results/             Weights, logs, test outcomes, scores and plots
│   ├── source/              Original Colab source snapshot
│   └── local_audit/         Post-run checks and behavior analysis
├── doc/                     Methods and mathematical definitions
├── docs/                    Interactive presentation served by GitHub Pages
└── tests/                   CPU regression tests
```

## Where to start

| I want to… | Open this path | What I will find |
| --- | --- | --- |
| Present the project | [`docs/index.html`](docs/index.html) | Interactive J/H walkthrough. [Open it online](https://burrrrrrrrr.github.io/ece-1508-RL/) or double-click the local file. |
| Read the methods | [`doc/README.md`](doc/README.md) | State variables, trading constraints, J controls, H actions and reward. |
| Follow one decision | [`demo.py`](demo.py) · [`src/engine.py`](src/engine.py#L299) | Run the CPU example, then trace `decision()` from observation to fill. |
| Find an algorithm | [`src/README.md`](src/README.md) | All 20 maintained modules, with the function for each learning rule. |
| Review J4 results | [Report](experiments/j4/report/README.md) · [Notebook](experiments/j4/J4_Experiment_Record.ipynb) | Test rankings, bootstrap intervals, exit replays, learning curves and seed differences. |
| Reproduce J4 | [Guide](experiments/j4/README.md) · [A100 notebook](experiments/j4/J_Track_Four_Learners_A100.ipynb) | Exact learner source and PPO weights. Training is disabled by default. |
| Verify J4 outcomes | [Archive guide](artifacts/j4/README.md) · [CPU check](artifacts/j4/inspect_run.py) | Recompute reported metrics from the saved requests and check all 345 model states. |
| Train V3 in Colab | [`experiments/v3/Dynamic_Hedging_V3_Final.ipynb`](experiments/v3/Dynamic_Hedging_V3_Final.ipynb) | Standalone notebook. Review mode is the default. [Open in Colab](https://colab.research.google.com/github/Burrrrrrrrr/ece-1508-RL/blob/main/experiments/v3/Dynamic_Hedging_V3_Final.ipynb). |
| Read V3 results | [`experiments/v3/report/`](experiments/v3/report/README.md) | Rankings, tail losses, paired intervals, ablations and figures. |
| Redraw V3 charts | [`experiments/v3/V3_Experiment_Record.ipynb`](experiments/v3/V3_Experiment_Record.ipynb) | Embedded data and plots. Run section 9 on CPU. |
| Inspect a V3 model | [`artifacts/v3/inspect_run.py`](artifacts/v3/inspect_run.py) | Load the selected weights and check one fit against all 50,000 saved outcomes. |
| Run regression tests | [`tests/`](tests/) | Account, execution, margin, cost and checkpoint-cache checks. |

**Edit [`src/`](src/).** [`artifacts/v3/source/`](artifacts/v3/source/) preserves the exact code used for the recorded Colab run. The [experiment guide](experiments/v3/README.md#recorded-run-and-current-code) explains subsequent fixes.

## Where the code lives

| Stage | Source files | Entry point |
| --- | --- | --- |
| Generate requests and quotes | [`src/market.py`](src/market.py) | `generate` |
| Fund the account and execute trades | [`src/engine.py`](src/engine.py) | `initial`, `obs`, `decision`, `execution` |
| J · Hybrid PPO and convex sizing | [`src/learning.py`](src/learning.py#L70) · [`src/solver.py`](src/solver.py#L209) | `hybrid_logp`, `joint` |
| J4 · Four additional learners | [MC + V](artifacts/j4/source/j_agents.py) · [Hybrid SAC](artifacts/j4/source/j_sac.py) · [MP-DQN variants](artifacts/j4/source/j_mp.py) | [Implementation map](experiments/j4/README.md#code-map) |
| H · Masked actions and five learners | [`src/engine.py`](src/engine.py#L233) · [`src/learning.py`](src/learning.py#L247) | `menu`, `Agent.act` |
| Collect episodes and learn from terminal returns | [`src/rollout.py`](src/rollout.py) · [`src/learning.py`](src/learning.py#L37) | `Runner.collect`, `paired_reward`, `Agent.update` |
| Train, select checkpoints and test | [`src/final.py`](src/final.py) · [`src/design.py`](src/design.py) · [`src/fit.py`](src/fit.py) | `run`, `schedule`, `train`, `validation`, `test` |
| Calculate scores and draw figures | [`src/statistics_v3.py`](src/statistics_v3.py) · [`src/plots_v3.py`](src/plots_v3.py) | `run` in each module |

## Where the data lives

The [V3 archive](artifacts/v3/README.md) occupies about 486 MiB. The [J4 archive](artifacts/j4/README.md) adds about 336 MiB. All markets and portfolios are simulated. Read the [V3 report](experiments/v3/report/) or the [J4 report](experiments/j4/report/) directly on GitHub.

The following paths refer to V3. The [J4 file guide](artifacts/j4/README.md#file-guide) covers the new experiment.

| What to look up | Repository path |
| --- | --- |
| Simulation settings, seeds and test allocation | [`artifacts/v3/results/protocol_v3.json`](artifacts/v3/results/protocol_v3.json) |
| Model choices for each method and seed | [`artifacts/v3/results/locked.json`](artifacts/v3/results/locked.json) |
| 85 PyTorch files with 680 model states | [`artifacts/v3/results/weights/`](artifacts/v3/results/weights/) |
| Training logs and validation scores | [`artifacts/v3/results/training/`](artifacts/v3/results/training/) · [`validation/`](artifacts/v3/results/validation/) |
| Per-request outcomes and accounting checks | [`artifacts/v3/results/test/`](artifacts/v3/results/test/) · [`test_audit/`](artifacts/v3/results/test_audit/) |
| Overall ranking and individual fits | [`artifacts/v3/results/analysis/overall.csv`](artifacts/v3/results/analysis/overall.csv) · [`by_seed.csv`](artifacts/v3/results/analysis/by_seed.csv) |
| Original plots and follow-up checks | [`artifacts/v3/results/plots/`](artifacts/v3/results/plots/) · [`artifacts/v3/local_audit/`](artifacts/v3/local_audit/) |

For example, H Masked PPO with seed 11 selected batch 480. Look up `chosen → 11 → h` in [the selection record](artifacts/v3/results/locked.json), load [`11_480.pt`](artifacts/v3/results/weights/11_480.pt) and read `h_11` in each test block. The [data guide](artifacts/v3/README.md) explains every model key and outcome column.

## Run the CPU demo

Use Python 3.11–3.13. Run the following commands from a terminal with Git and Python installed.

```bash
git clone --depth 1 https://github.com/Burrrrrrrrr/ece-1508-RL.git
cd ece-1508-RL
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. From the repository root, install the [dependencies](requirements.txt) and run the demo.

```bash
python -m pip install -r requirements.txt
python demo.py --seed 123
```

Seed 123 starts with ten short call–put pairs and CNY 3,700,298. This illustrative example gives J neutral Greek targets and H action 8. Both face the same one-second fill delay. It uses no fitted weights.

```text
Choice   Holdings after 1 s             Result        Cost (CNY)
HOLD     [-10, -10, 0, 0, 0, 0]         held                0.00
J        [-6, -5, 1, 1, 1, 1]           filled          1,188.43
H        [-10, -10, 5, 5, 0, 0]         filled            753.68
```

Each pair of columns shows call and put lots for the core, same-expiry wings and next expiry. Negative lots are short. Costs cover this decision only.

## Check a fitted policy

```bash
python artifacts/v3/inspect_run.py --method h --seed 11
```

This loads H Masked PPO and recomputes its score from stored outcomes. Seed 11 scored **−638.13 bp**. Across five training seeds, H averaged **−605.65 bp**, J averaged **−638.28 bp** and HOLD scored **−1,484.76 bp**. The score subtracts mean loss in the worst 5% of paths from mean net return. Smaller tail losses account for most of the gain. Early exits shortened exposure, and average net returns remained negative.

## Verify or retrain

```bash
python -m unittest discover -s tests -v
python src/learning_checks.py
python src/solver_check.py artifacts/v3/results/preflight/solver_cases.npz
python experiments/v3/build_notebook.py --check
python experiments/j4/build_notebook.py --check
python artifacts/j4/inspect_run.py
```

[Account and execution tests](tests/test_v3.py) and [evaluation cache tests](tests/test_evaluation.py) run on CPU. The other commands check the six learners, compare J with Clarabel and check the notebook against the source.

The final two checks verify J4 against its archived trainer, weights and per-request outcomes. See [J4 replication](experiments/j4/README.md) for the optional figure rebuild and training commands.

For a new V3 fit, use the [A100 instructions](experiments/v3/README.md#run-a-new-experiment). The recorded experiment remains in `artifacts/v3/`. The CLI writes new results to `results/` in the directory where you launch it.
