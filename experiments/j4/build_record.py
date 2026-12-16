"""Recreate the notebook, figure book and descriptive tables from the archived run."""
import base64
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import zlib

import matplotlib
matplotlib.use("Agg")
import nbformat as nb
from matplotlib.backends.backend_pdf import PdfPages

from aggregate import tables
from figures import draw, PLOTS

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report"
NOTEBOOK = HERE / "J4_Experiment_Record.ipynb"
GITHUB = "https://github.com/Burrrrrrrrr/ece-1508-RL/blob/main/"
META = "j4_plot_tables"
DATE = datetime(2026, 12, 16, 17, 15, 39, tzinfo=timezone.utc)


def notebook_link(match):
    relative = match[1]
    path = (REPORT / relative).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return "](" + GITHUB + path.relative_to(HERE.parents[1]).as_posix() + ")"


def sections():
    text = (REPORT / "README.md").read_text(encoding="utf-8")
    text = text.replace("[Standalone results notebook](../J4_Experiment_Record.ipynb)",
                        "[Read the report on GitHub](./README.md)")
    for chunk in re.split(r"\n\n(?=## |!\[|\*Figure )", text):
        if chunk.startswith("!["):
            image = REPORT / re.search(r"\]\((.+?)\)", chunk)[1]
            raw = base64.b64encode(image.read_bytes()).decode("ascii")
            cell = nb.v4.new_markdown_cell(chunk.strip().replace("figures/", "attachment:"))
            cell.attachments = {image.name: {"image/png": raw}}
            yield cell
        else:
            yield nb.v4.new_markdown_cell(re.sub(r"\]\((\.\.?/[^)]+)\)", notebook_link, chunk.strip()))


DATA = '''# Load only CSV data. This cell runs without a GPU or the original training ZIP.
import base64, io, json, sys, zlib
from pathlib import Path
import pandas as pd

record = Path("J4_Experiment_Record.ipynb")
if not record.is_file():
    record = Path("experiments/j4") / record.name
if not record.is_file() and "__vsc_ipynb_file__" in globals():
    record = Path(__vsc_ipynb_file__)
if record.is_file():
    metadata = json.loads(record.read_text(encoding="utf-8"))["metadata"]
elif "google.colab" in sys.modules:
    from urllib.request import urlopen
    url = "https://raw.githubusercontent.com/Burrrrrrrrr/ece-1508-RL/main/experiments/j4/J4_Experiment_Record.ipynb"
    with urlopen(url, timeout=45) as response:
        metadata = json.load(response)["metadata"]
else:
    raise FileNotFoundError("Set record to the path of J4_Experiment_Record.ipynb.")
contents = json.loads(zlib.decompress(base64.b64decode(metadata["j4_plot_tables"])))
data = {name: pd.read_csv(io.StringIO(text)) for name, text in contents.items()}
print("Loaded", len(data), "plot tables. No training or inference.")'''

HOW = """## 9. Replot on CPU

This notebook embeds all eleven images and the tables needed to reproduce them. The cells below are optional. Locally, keep the original notebook name or edit the path in the first cell. Colab can read the published notebook's table metadata if it has no local copy. The only plotting dependencies are NumPy, pandas and Matplotlib.

The training data here are 16-batch summaries. For every individual update, open the [original training logs](https://github.com/Burrrrrrrrr/ece-1508-RL/tree/main/artifacts/j4/results/training). The plotted tail curves and subgroup scores were derived from the stored request arrays by [aggregate.py](https://github.com/Burrrrrrrrr/ece-1508-RL/blob/main/experiments/j4/aggregate.py).

The final cell displays one figure. Set `preview` to a number from 1 through 11, or set `export` to a directory to write the complete set of PNGs.
"""
PREVIEW = '''preview = 2
export = None  # For example, Path("j4_figures")
if export is not None:
    draw(data, Path(export))
with plt.rc_context(STYLE):
    fig = PLOTS[preview - 1](data)
    plt.show()
    plt.close(fig)'''


def build():
    data = tables()
    folder = REPORT / "tables"
    folder.mkdir(exist_ok=True)
    csv = {name: d.to_csv(index=False, lineterminator="\n") for name,d in data.items()}
    for name in ("behavior", "subgroups", "tails", "training", "selected"):
        (folder / f"{name}.csv").write_bytes(csv[name].encode())
    with PdfPages(REPORT / "J4_Figures.pdf", metadata={
        "Title": "J4 | Dynamic option hedging", "CreationDate": DATE, "ModDate": DATE,
    }) as pdf:
        draw(data, REPORT / "figures", pdf)
    notebook = nb.v4.new_notebook()
    notebook.metadata.kernelspec = dict(name="python3", display_name="Python 3", language="python")
    notebook.metadata[META] = base64.b64encode(zlib.compress(json.dumps(csv).encode(), 9)).decode("ascii")
    cells = list(sections())
    assert sum("attachments" in cell for cell in cells) == len(PLOTS) == 11
    cells.extend([nb.v4.new_markdown_cell(HOW), nb.v4.new_code_cell(DATA)])
    code = (HERE / "figures.py").read_text(encoding="utf-8").strip()
    for block in re.split(r"\n\n(?=def (?:test_metrics|behavior|subgroups|ribbons|diagnostics|controls|validation|stability|tails)\()", code):
        cells.append(nb.v4.new_code_cell(block.strip(), metadata={"jupyter":{"source_hidden":True}}))
    cells.append(nb.v4.new_code_cell(PREVIEW))
    for i,c in enumerate(cells):
        c.id = f"j4-{i:02}"
        if c.cell_type == "code":
            compile(c.source, c.id, "exec")
    notebook.cells = cells
    nb.validate(notebook)
    NOTEBOOK.write_bytes((nb.writes(notebook)+"\n").encode())
    print(f"Built {len(PLOTS)} figures, {len(data)} tables and {NOTEBOOK.name}")


if __name__ == "__main__":
    build()
