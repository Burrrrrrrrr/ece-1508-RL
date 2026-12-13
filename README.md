# Dynamic option hedging with reinforcement learning

**ECE 1508 · Fall 2026** · [Interactive walkthrough](https://burrrrrrrrr.github.io/ece-1508-RL/) · [Results and 11 plots](experiments/v3/report/README.md) · [Methods](doc/README.md)

How much downside risk can a policy remove after paying for its trades? We compare two approaches on the same simulated option portfolios. **J** learns when to exit and how to balance six risk controls. A convex optimizer converts those controls into trades. **H** selects a feasible adjustment from a 16-action menu. Five learning algorithms share that menu.

The repository includes the V3 simulation, course demo and [full experiment export](artifacts/v3/). All paths are synthetic. The simulator generates its own inputs and has no brokerage connection.

**[Model weights](artifacts/v3/results/weights/) · [Training logs](artifacts/v3/results/training/) · [Validation](artifacts/v3/results/validation/) · [Test outcomes](artifacts/v3/results/test/) · [Scores](artifacts/v3/results/analysis/overall.csv)**

A full clone includes about 486 MiB of unpacked experiment files. To view the plots without downloading data, open the [browser report](experiments/v3/report/README.md).

## Run the CPU demo

Use **Python 3.11–3.13**. From a terminal with Git and Python installed, run

```bash
git clone https://github.com/Burrrrrrrrr/ece-1508-RL.git
cd ece-1508-RL
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run

```bash
python -m pip install -r requirements.txt
python demo.py --seed 123
```

For just [the demo](demo.py), NumPy and PyTorch suffice. No GPU, market files or model weights are required. The script generates quotes, chooses a funded short straddle by its opening conditions and gives each alternative the same account and one-second execution delay.

### Example input and output

Seed 123 starts with ten short call–put pairs and CNY 3,700,298 in initial capital. J receives neutral Greek targets. H chooses action 8, which sets both wings to five long lots. These example choices let you inspect execution without training.

```text
Choice   Holdings after 1 s             Result        Cost (CNY)
HOLD     [-10, -10, 0, 0, 0, 0]         held                0.00
J        [-6, -5, 1, 1, 1, 1]           filled          1,188.43
H        [-10, -10, 5, 5, 0, 0]         filled            753.68
```

Read the six signed lots as call and put at the opening strikes, the two same-expiry wings, then the next-expiry call and put. Negative lots are short. Cost includes this decision's spread, impact and fees. Comparing single trades cannot establish which policy performs best over an episode.

## Explore the project

| Goal | Start here |
| --- | --- |
| Present the project | Open the [walkthrough](https://burrrrrrrrr.github.io/ece-1508-RL/) or open [docs/index.html](docs/index.html) locally in a browser. |
| Inspect the simulator and policies | [Account, J controls, H actions and reward](doc/README.md) · [Python module map](experiments/v3/README.md#source-map) |
| Load trained weights on CPU | Run `python artifacts/v3/inspect_run.py --method h --seed 11` to load the selected model and independently check its score from recorded outcomes. [Data guide](artifacts/v3/README.md) |
| Read the recorded results | [Full experiment record](experiments/v3/report/README.md) · [Notebook with embedded data](experiments/v3/V3_Experiment_Record.ipynb) |
| Recreate the figures on CPU | Launch `jupyter lab` and open the results notebook under `experiments/v3/`. Run the cells in section 9. Keep the notebook's original filename. |
| Run a new experiment | [Training notebook](experiments/v3/Dynamic_Hedging_V3_Final.ipynb) · [A100 setup and launch instructions](experiments/v3/README.md#run-a-new-experiment) |

The training notebook defaults to CPU review. In a local clone it finds the results notebook beside it. Only `RUN_TRAINING = True` or `python -Bu final.py --train` from `experiments/v3/` starts the full GPU run. The formal configuration requires a CUDA-enabled NVIDIA A100 with NVRTC.

## What the experiment found

On **50,000 shared simulated requests**, H Masked PPO ranked first (−605.65 bp), followed by J Hybrid PPO (−638.28 bp). HOLD scored −1,484.76 bp. The score subtracts average loss in the worst 5% of paths from mean net return. Each learned policy's score is averaged over five fitted seeds. The biggest gains came from smaller tail losses. Early exits reduced exposure, and average net returns remained negative.

The [recorded comparison](experiments/v3/report/README.md#ranking) includes all six learners, HOLD, an integer Delta rule and fixed wings. The notebook embeds the tables behind the plots. The [selection record](artifacts/v3/results/locked.json) identifies each fitted policy's checkpoint. See the [reproduction notes](experiments/v3/README.md#recorded-run-and-current-code) for the scope of the archived results and subsequent code changes.

## Check the code

Run from the repository root with the environment activated.

```bash
python -m unittest discover -s tests -v
python experiments/v3/learning_checks.py
python experiments/v3/build_notebook.py --check
```

These CPU checks cover execution, margin, cost reporting, evaluation cache validity, six learner updates and agreement between the Python sources and the generated notebook. They do not start a formal training run.
