"""Rebuild the standalone J4 Colab trainer using only the Python standard library."""

import argparse
import base64
import json
import textwrap
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "artifacts" / "j4" / "source"
NOTEBOOK = HERE / "J_Track_Four_Learners_A100.ipynb"

INTRO = """\
# J track | Four learners and one frozen PPO reference

How much does the learning rule matter when all five policies use the same
exit decision and the same convex hedge planner? This notebook reproduces the
J4 simulation from the [archived source](https://github.com/Burrrrrrrrr/ece-1508-RL/tree/main/artifacts/j4/source).
It contains all 24 Python modules and the five selected V3 Hybrid PPO weights.

**To read the results**, open the [experiment report](https://github.com/Burrrrrrrrr/ece-1508-RL/tree/main/experiments/j4/report).
Running this notebook with its default settings only prints the protocol.

**To train in Colab**, select an NVIDIA A100 runtime, set `RUN_TRAINING = True`
in the first code cell and choose **Run all**. The recorded run took about
84 minutes on an 80 GB A100. Training uses Colab compute and installs missing
solver packages. No Drive mount, repository checkout or data upload is needed.

| Stage | Protocol |
| --- | --- |
| Fit | Hybrid MC + V, Hybrid SAC, MP-DQN with Double Q and Quantile MP-DQN each learn on the same 512 batches of 512 simulated requests for each seed (11, 29, 47, 71, 97). |
| Select | Score checkpoints at 32-batch intervals on 8,192 common validation requests. Select the highest score per learner and seed, breaking ties by lower cost and then earlier batch. |
| Test | Evaluate the four selected policies and frozen Hybrid PPO on 50,000 fresh requests. Include HOLD, template Delta, fixed wings and separate exit-only replays. |
| Compare | Compute mean net return minus the average loss in the worst 5% for each seed, then average over seeds. Use 5,000 paired request resamples for the four comparisons with PPO. |

**Storage and recovery.** The last cell streams progress and requests a ZIP
download after each seed and at completion. After an interruption, re-run the
last cell in the **same runtime** to resume from the most recent saved checkpoint.
Restart files are temporary. Save `HD_J4_results.zip` before deleting the runtime.
If the browser blocks automatic downloads, use Colab's Files panel and open
`/content/hd_j4_20261216/`.
"""

MODE = """\
RUN_TRAINING = False  # Set to True only for a full Colab A100 run.

if RUN_TRAINING is not True:
    print("Training is off. No GPU, installations or downloads are needed.")
    print("J4 | 4 learners | 5 seeds | 512 x 512 requests per fit")
    print("Validation: 8,192 requests | Test: 50,000 requests | Frozen reference: V3 PPO")
"""

SETUP = """\
if RUN_TRAINING is True:
    import importlib.util
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    import torch
    from google.colab import files

    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Choose an A100 runtime and run all cells again.")
    WORK = Path("/content/hd_j4_20261216")
    WORK.mkdir(parents=True, exist_ok=True)
    packages = ("cvxpy", "clarabel", "numpy", "scipy")
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    print("GPU", torch.cuda.get_device_name(), "PyTorch", torch.__version__, "Workspace", WORK)
"""

TRAIN = """\
def run_experiment():
    import fcntl

    with (WORK / "run.lock").open("a") as guard, (WORK / "run.log").open("a") as log:
        # Leave the lock with the subprocess if Colab interrupts the output stream.
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proc = subprocess.Popen(
            [sys.executable, "-Bu", "final.py", "--train"],
            cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, pass_fds=(guard.fileno(),),
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        )
        print("J4 process", proc.pid, flush=True)
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(line.rstrip(), flush=True)
            if '"phase": "seed_backup"' in line:
                try:
                    files.download(str(WORK / json.loads(line)["file"]))
                except Exception as error:
                    print("Backup retained in the runtime.", error)
        if proc.wait():
            raise RuntimeError("Check run.log, then resume in the same runtime.")
    files.download(str(WORK / "HD_J4_results.zip"))


if RUN_TRAINING is True:
    run_experiment()
"""


def cell(name, body, title=None):
    metadata = {"id": name}
    if title:
        body = f"#@title {title}\n" + body
        metadata["cellView"] = "form"
    item = dict(id=name, metadata=metadata, source=body.strip().splitlines(keepends=True))
    if name == "overview":
        return dict(item, cell_type="markdown")
    compile(body, name, "exec")
    return dict(item, cell_type="code", execution_count=None, outputs=[])


def build():
    modules = []
    for path in sorted(SOURCE.glob("*.py")):
        code = path.read_text(encoding="utf-8")
        compile(code, path.name, "exec")
        modules.append(f"        {path.name!r}: {code!r},\n")
    if len(modules) != 24:
        raise ValueError("Expected the 24 modules from the J4 source export.")
    sources = (
        "if RUN_TRAINING is True:\n"
        "    source_files = {\n" + "".join(modules) + "    }\n"
        "    for name, source in source_files.items():\n"
        "        (WORK / name).write_bytes(source.encode('utf-8'))\n"
        "    print('Python modules', len(source_files))\n"
    )
    payload = base64.b64encode((SOURCE / "reference.pt").read_bytes()).decode("ascii")
    weights = (
        "if RUN_TRAINING is True:\n"
        "    import base64\n"
        "    weights = (\n" + "".join(f"        {s!r}\n" for s in textwrap.wrap(payload, 512))
        + "    )\n"
        "    (WORK / 'reference.pt').write_bytes(base64.b64decode(weights))\n"
        "    print('Five frozen V3 checkpoints ready')\n"
    )
    return dict(
        nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
        cells=[
            cell("overview", INTRO),
            cell("mode", MODE),
            cell("environment", SETUP),
            cell("sources", sources, "Write the archived J4 Python modules"),
            cell("models", weights, "Restore the five frozen V3 PPO checkpoints"),
            cell("train", TRAIN),
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare without writing.")
    args = parser.parse_args()
    expected = build()
    if args.check:
        if json.loads(NOTEBOOK.read_text(encoding="utf-8")) != expected:
            raise SystemExit(f"Regenerate {NOTEBOOK.name} using {Path(__file__).name}.")
        print("J4 notebook matches the archived modules and PPO weights.")
    else:
        data = json.dumps(expected, ensure_ascii=False, indent=1) + "\n"
        NOTEBOOK.write_bytes(data.encode("utf-8"))
        print("Wrote", NOTEBOOK.name)


if __name__ == "__main__":
    main()
