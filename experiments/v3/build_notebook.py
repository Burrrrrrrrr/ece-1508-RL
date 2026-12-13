"""Build the standalone V3 notebook from the maintained Python modules in src/.

Run python build_notebook.py to regenerate it, or pass --check to verify the
committed notebook. Building uses only the Python standard library. It never
imports the training stack, executes a cell, or reads any results.
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "src"
NOTEBOOK = HERE / "Dynamic_Hedging_V3_Final.ipynb"

INTRO = """\
# Dynamic option hedging | V3.1

Can a learned policy reduce losses on the worst simulated paths after trading costs?
J Hybrid PPO chooses an exit or six controls for a convex hedge planner.
Five H policies choose from the same 16-action menu with infeasible actions masked.
All policies face the same simulated requests, execution rules and risk checks.

### Choose a run

| Goal | Runtime and steps | What the notebook does |
| --- | --- | --- |
| Review the completed run | Use a CPU. Leave `RUN_TRAINING = False` and run all cells. In Colab, choose `HD_V3_results.zip` if prompted. | Read 14 CSVs, display the paired results and regenerate ten figures and a PDF. No training, model loading or inference. |
| Train from scratch | Choose an NVIDIA A100 runtime. Set `RUN_TRAINING = True` and run all cells. No input archive is needed. | Check the simulator, tune J, fit five seeds, lock checkpoints, evaluate on fresh requests and export archives. The reference run took about two hours on an A100 with 80 GB. |

**Local Jupyter.** Use Python 3.11+ with IPython, NumPy, pandas and Matplotlib.
For review in a clone, keep the two notebooks together. The default reads the tables
embedded in `V3_Experiment_Record.ipynb` if the local ZIP is absent. To review a
different export, set `RESULTS_ZIP` to its path.
Training also needs a CUDA build of PyTorch, NVRTC, SciPy, CVXPY and Clarabel.
In Colab, the setup cell installs missing analysis or solver packages for training.
For local training from the source directory, use `python -Bu final.py --train`.

**Scope.** The generator samples six product families and eleven product labels on a
synthetic 2024 session clock. An account can hold six options. Trading decisions occur
every five trading minutes, fills follow one second later, and risk checks run every
minute. Holdings may span 0, 1, 3, 5 or 10 trading days. The results describe one
simulation with stylized liquidity, fees and margin. They provide no estimate of
historical profitability.
"""

PROTOCOL = """\
## 1. Read the protocol and choose a mode

| Stage | Fixed design |
| --- | --- |
| Checks | Compare independent ledgers, the convex solver, CUDA operators and graph execution. Benchmark widths 128, 256, 512, 1,024 and 2,048 on separate paths. The recorded evaluation width was 2,048. |
| J development | Cross actor learning rates **0.0003, 0.0001** with gradient norm limits **1, 5**, in that order. Fit each pair for 64 batches of 512 requests on seeds **163, 179**. Score on 2,048 common development requests. |
| Selection | Maximize mean development score across seeds. Break ties by lower cost, then grid order. The reference run selected **0.0003 and 1**. A new run performs the selection again. |
| Formal training | Use seeds **11, 29, 47, 71, 97**. Per seed, calibrate the loss threshold on 512 separate HOLD requests. Each policy then receives 512 paired batches of 512 requests. Update the threshold with weight 0.1 on each new loss quantile. |
| Validation | Replay the same 8,192 requests at initialization and every 32 batches. Batch 0 is diagnostic. Select each fit by highest score, then lower cost, then earlier batch. |
| Test | After selection, apply deterministic policies to 50,000 unseen requests. Include accounts that stayed flat. Average metrics across fitted seeds after scoring each fit. |
| Uncertainty | Share 5,000 paired path resamples across policies and seeds, with bootstrap seed **870031**. Report 95% and Bonferroni-adjusted 98.75% intervals for J and H PPO against HOLD and template Delta. These intervals condition on the fitted seeds. |

**Score** equals mean net return minus the mean loss in the worst 5% of outcomes,
in basis points of initial capital. A fractional boundary observation completes the
tail when needed. Higher scores are better.

The controls are HOLD, a Delta hedge made from integer templates and fixed wings
for short positions. Two additional PPO fits disable voluntary exits. Two separate
accounts replay only the exit times of the full policies. Risk stops remain active
in every arm. These comparisons can interact, so their effects need not add up.
"""

CONFIG = """\
from pathlib import Path

RUN_TRAINING = False  # Only True starts a full A100 run.
RESULTS_ZIP = Path("HD_V3_results.zip")  # Used only for review.
"""

SETUP = """\
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import zipfile

if type(RUN_TRAINING) is not bool:
    raise TypeError("RUN_TRAINING must be True or False.")

try:
    from google.colab import files as colab_files
except ImportError:
    colab_files = None

packages = ["numpy", "pandas", "matplotlib"]
if RUN_TRAINING:
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("Training requires an A100 runtime with CUDA-enabled PyTorch.")
    packages.extend(["scipy", "cvxpy", "clarabel"])

missing = [name for name in packages if importlib.util.find_spec(name) is None]
if missing:
    if RUN_TRAINING and colab_files is not None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    else:
        raise ImportError("Install missing packages with %pip install " + " ".join(missing))

# A fresh directory keeps every review separate from checkpoints and earlier runs.
training_workspace = RUN_TRAINING
prefix = "hd_v3_train_" if training_workspace else "hd_v3_review_"
WORK_DIR = Path(tempfile.mkdtemp(prefix=prefix, dir=Path.cwd()))
RESULTS = WORK_DIR / "results"
print("Mode", "Full A100 training" if RUN_TRAINING else "CPU results review")
print("Working directory", WORK_DIR)
"""

SECTIONS = [
    (
        "market",
        "2. Generate requests and simulate the account",
        """`market.py` samples paired call and put positions, session clocks, volatility
paths and executable quotes. `engine.py` applies the action menu, funding checks,
one-second fills and minute-level stops. `ledger.py` and `fast_audit.py` reconstruct
cash and positions independently using NumPy and PyTorch.

The source cells in steps 2–6 write the complete Python modules into the new
working directory. Run them in order. Expand a folded cell to inspect its source.
Writing a module does not execute it.""",
        "market engine ledger fast_audit",
    ),
    (
        "planner",
        "3. Turn J controls into integer positions",
        """The planner trades off Delta, Gamma and Vega tracking against stress losses,
collateral and trading costs. It runs 28 proximal iterations, then scores neighboring
integer positions and the current position. A separate CVXPY and Clarabel audit checks
the continuous objective and the integer decisions on 16 cases.""",
        "solver solver_check",
    ),
    (
        "learning",
        "4. Learn from complete episodes",
        """J Hybrid PPO and H Masked PPO use four updates and clip probability ratios
to [0.8, 1.2]. H Monte Carlo uses one policy update with a value baseline.
H Double DQN, H discrete SAC and H QR-DQN use 16 replay updates of 4,096
transitions per batch. The replay capacity is 524,288. SAC uses temperature
0.04 and QR-DQN uses 32 quantiles. Each network has two 64-unit SiLU hidden
layers. The common HOLD return enters the training reward only.""",
        "learning learning_checks rollout",
    ),
    (
        "cuda",
        "5. Check accelerated operators",
        """The CUDA kernels implement J sizing, H menu construction and account
transitions. The training driver checks them against the reference paths before
full-scale evaluation. The ledger uses FP64 and policy networks use FP32.
The CPU review reads no device state.""",
        "cuda_solver cuda_menu cuda_execution",
    ),
    (
        "protocol",
        "6. Connect training, evaluation and reporting",
        """`witness.py`, `pilot.py` and `bench.py` check the runtime and choose an
evaluation width while the training batch stays fixed at 512. `design.py`
defines the disjoint scenario blocks. `fit.py` tunes J, trains all fits and
selects snapshots. `statistics_v3.py` computes paired scores and intervals.
`plots_v3.py` draws all figures. `final.py` coordinates the full run and
archives the results.""",
        "witness pilot design bench fit statistics_v3 plots_v3 final",
    ),
]

REVIEW = """\
import base64
from collections import Counter
from contextlib import contextmanager
from io import BytesIO
import stat


@contextmanager
def open_results_archive(path):
    path = Path(path).expanduser()
    if path == Path("HD_V3_results.zip") and not path.is_file():
        for folder in (Path.cwd(), Path("experiments/v3")):
            record = folder / "V3_Experiment_Record.ipynb"
            if record.is_file():
                print("Reading embedded tables from", record)
                meta = json.loads(record.read_text(encoding="utf-8"))["metadata"]
                payload = base64.b64decode(meta["hd_v3_records"]["payload"])
                with zipfile.ZipFile(BytesIO(payload)) as archive:
                    yield archive
                return
        path = Path.home() / "Downloads" / path.name
    if path.is_file():
        print("Reading", path)
        with zipfile.ZipFile(path) as archive:
            yield archive
        return
    if colab_files is None:
        raise FileNotFoundError("Set RESULTS_ZIP to the completed HD_V3_results.zip.")

    print("Choose one HD_V3_results.zip file.")
    # Keep the browser upload away from all module and output paths.
    with tempfile.TemporaryDirectory(dir=WORK_DIR) as staging:
        previous = Path.cwd()
        try:
            os.chdir(staging)
            uploaded = colab_files.upload()
        finally:
            os.chdir(previous)
        if len(uploaded) != 1 or not next(iter(uploaded)).lower().endswith(".zip"):
            raise ValueError("Expected a single results ZIP.")
        with zipfile.ZipFile(BytesIO(next(iter(uploaded.values())))) as archive:
            yield archive


def read_plot_inputs(archive, root):
    # Destination paths come exclusively from this fixed list.
    required = [
        f"{folder}/{seed}.csv"
        for folder in ("training", "validation")
        for seed in (11, 29, 47, 71, 97)
    ]
    required += [f"analysis/{name}.csv" for name in ("overall", "primary", "by_seed", "subgroups")]
    counts = Counter(archive.namelist())
    prefix = "results/" if "results/training/11.csv" in counts else ""
    limit = 8 * 1024 * 1024  # Largest CSV in the reference run is under 3 MiB.
    for relative in required:
        name = prefix + relative
        if counts[name] != 1:
            raise ValueError(f"Missing or duplicate CSV in results ZIP: {name}")
        info = archive.getinfo(name)
        kind = stat.S_IFMT(info.external_attr >> 16)
        if kind not in (0, stat.S_IFREG) or not 0 < info.file_size <= limit:
            raise ValueError(f"Invalid CSV entry: {name}")
        with archive.open(info) as stream:
            data = stream.read(limit + 1)
        if len(data) != info.file_size:
            raise ValueError(f"Invalid CSV size: {name}")
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(data)
    print("Loaded", len(required), "CSV files.")


def render_review(path):
    with open_results_archive(path) as archive:
        read_plot_inputs(archive, RESULTS)
    # Use the plotting module written by this notebook. No ZIP member is imported.
    spec = importlib.util.spec_from_file_location("v3_plots", WORK_DIR / "plots_v3.py")
    plots = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plots)
    return plots.run(RESULTS)
"""

TRAIN = """\
def download_if_colab(path):
    print("Saved", path)
    if colab_files is not None:
        try:
            colab_files.download(str(path))
        except Exception as error:
            print("Download the file manually from the runtime.", error)


def train_all():
    if RUN_TRAINING is not True or not training_workspace:
        raise RuntimeError("Select training mode and run the setup before starting a fit.")
    env = dict(
        os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg",
    )
    command = [sys.executable, "-Bu", "final.py", "--train"]
    with (WORK_DIR / "run.log").open("a", encoding="utf-8") as log:
        with subprocess.Popen(
            command, cwd=WORK_DIR, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        ) as process:
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line.rstrip(), flush=True)
                    if line.startswith('{"utc":') and '"phase": "seed_backup"' in line:
                        download_if_colab(WORK_DIR / json.loads(line)["file"])
            except KeyboardInterrupt:
                process.terminate()
                raise
            if process.wait():
                raise RuntimeError("Inspect run.log and rerun the execution cell to resume.")
    download_if_colab(WORK_DIR / "HD_V3_results.zip")
    return sorted((RESULTS / "plots").glob("*.png"))
"""

EXECUTE = """\
if RUN_TRAINING is not training_workspace:
    raise RuntimeError("The mode changed. Rerun setup and all source cells first.")

if RUN_TRAINING:
    figures = train_all()
else:
    # Repeating this cell preserves an earlier review, even after a partial upload.
    if RESULTS.exists():
        RESULTS = Path(tempfile.mkdtemp(prefix="results_", dir=WORK_DIR))
    figures = render_review(RESULTS_ZIP)

pdf = RESULTS / "plots" / "figures.pdf"
if len(figures) != 10 or not pdf.is_file():
    raise RuntimeError("Expected ten figures and one PDF from the complete V3 run.")
print("Figures", len(figures))
print("PDF", pdf)
"""

SUMMARY = """\
import pandas as pd
from IPython.display import Image, display

overall = pd.read_csv(RESULTS / "analysis" / "overall.csv")
primary = pd.read_csv(RESULTS / "analysis" / "primary.csv")
main = ["j", "h", "mc", "ddqn", "sac", "qr", "hold", "delta", "fixed"]
names = {
    "j": "J Hybrid PPO", "h": "H Masked PPO", "mc": "H MC + V",
    "ddqn": "H Double DQN", "sac": "H Discrete SAC", "qr": "H QR-DQN",
    "hold": "HOLD", "delta": "Delta hedge", "fixed": "Fixed wings",
}
metrics = ["method", "n", "seeds", "mean_bp", "cvar95_bp", "score_bp", "cost_bp", "exit_rate"]
contrasts = ["method", "baseline", "delta_score_bp", "lo95_bp", "hi95_bp", "lo9875_bp", "hi9875_bp"]
ranked = overall.loc[overall.method.isin(main), metrics].sort_values("score_bp", ascending=False)
display(ranked.replace({"method": names}).set_index("method").round(4))
display(primary[contrasts].replace({"method": names, "baseline": names}).round(4))


def show_figures(paths):
    for path in paths:
        display(Image(filename=str(path), width=1050))
"""


def build():
    cells = []

    def add(kind, key, text, *, module=False):
        cell = {
            "id": key,
            "cell_type": kind,
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }
        if kind == "code":
            if module:
                cell["metadata"]["jupyter"] = {"source_hidden": True}
            else:
                compile(text, key, "exec")
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", "introduction", INTRO)
    add("markdown", "design", PROTOCOL)
    add("code", "choose-mode", CONFIG)
    add("code", "prepare", SETUP)
    for key, title, description, modules in SECTIONS:
        add("markdown", key, f"## {title}\n\n{description}\n")
        for name in modules.split():
            path = SOURCE / f"{name}.py"
            source = path.read_text(encoding="utf-8")
            compile(source, path.name, "exec")
            header = f'%%writefile "{{WORK_DIR}}/{path.name}"\n'
            add("code", "source-" + name, header + source, module=True)

    add(
        "markdown",
        "review",
        """## 7. Prepare the CPU review

The next cell defines the archive reader. It copies only the five training CSVs,
five validation CSVs and four analysis tables the figures need. It ignores every
other ZIP entry, including archived Python files, model weights and saved plots.
The review uses the original summary tables and confidence intervals. It does
not recompute the bootstrap.
""",
    )
    add("code", "read-results", REVIEW)
    add(
        "markdown",
        "training",
        """## 8. Prepare the optional A100 run

This cell defines the launcher. Training starts in step 9 only if you set
`RUN_TRAINING = True` in step 1. Keep the runtime connected and save each seed
archive when prompted. The complete archive is `HD_V3_results.zip`.
""",
    )
    add("code", "training-driver", TRAIN)
    add(
        "markdown",
        "run",
        """## 9. Run the selected mode

**Resume a stopped training process** by rerunning just the cell below in the same
kernel after checking `run.log`. Training saves a local recovery checkpoint every
32 batches. Completed stages are reused. Running setup again creates an empty
working directory. A runtime reset can erase local checkpoints.

**Review again** by changing `RESULTS_ZIP` and rerunning this cell and the
display cells. Each review writes to a new directory.
""",
    )
    add("code", "execute", EXECUTE)
    add(
        "markdown",
        "tables",
        """## 10. Interpret the paired test

The first table ranks the six full policies and three fixed rules. Read the score
alongside average return, tail loss, costs and the fraction of voluntary exits.
A score improvement can come from shorter exposure even when average net returns
remain negative.

The second table gives the four planned score differences in basis points.
A positive difference favors the learned policy. Use `lo9875_bp` and `hi9875_bp`
for the simultaneous comparison across all four contrasts.
""",
    )
    add("code", "display-tables", SUMMARY)
    add(
        "markdown",
        "test-figures",
        """### Paired effects, exits and subgroups

The test panels separate the adjusted comparisons from the descriptive exit
and subgroup analyses. Small dots show variation across training seeds.
""",
    )
    add("code", "display-test", "show_figures(figures[6:])\n")
    add(
        "markdown",
        "validation-figures",
        """### Validation checkpoints

Inspect the gain over each fixed policy and the effects of disabling hedges
or voluntary exits. The same validation requests are used at every checkpoint.
""",
    )
    add("code", "display-validation", "show_figures(figures[4:6])\n")
    add(
        "markdown",
        "learning-figures",
        """### Learning curves

These panels use 16-batch trailing means within each seed. The shaded ranges
show seed dispersion. Review update sizes, clipping and the gap between proposed
and executed hedges alongside the validation results.
""",
    )
    add("code", "display-learning", "show_figures(figures[:4])\n")
    add(
        "markdown",
        "export",
        """### Save the figures

The PDF contains all ten figures in numerical order. In Colab, uncomment the
last line to download it. Local users can open the path printed below.
""",
    )
    add("code", "export-figures", "print(pdf)\n# download_if_colab(pdf)\n")

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the notebook needs rebuilding.")
    args = parser.parse_args()
    content = json.dumps(build(), ensure_ascii=False, indent=1) + "\n"
    if args.check:
        if not NOTEBOOK.exists() or content != NOTEBOOK.read_text(encoding="utf-8"):
            parser.error("Notebook is out of date. Run python build_notebook.py.")
        print("Notebook matches the current sources.")
    else:
        NOTEBOOK.write_text(content, encoding="utf-8", newline="\n")
        print("Wrote", NOTEBOOK.name)


if __name__ == "__main__":
    main()
