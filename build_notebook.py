"""Build and execute Jupyter notebooks from the `# %%`-delimited scripts in src/.

Each script is the single source of truth; the notebook is built from it and executed in a fresh kernel with the
project root as working directory.

Usage:
    python build_notebook.py                     # the four analysis stages, in order (see STAGES)
    python build_notebook.py colab               # notebooks/Scania_APS_Colab.ipynb (built from src/colab_notebook_source.py)
    python build_notebook.py aps_analysis        # one stage only
    python build_notebook.py --no-exec           # build without executing
"""
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
STAGES = [
    "aps_analysis",                      # original pipeline, revised wording; fresh refit -> outputs/rerun_original_pipeline/
    "followup_01_audit_uncertainty",     # audit of archived test result + bootstrap (reads archive only)
    "followup_02_lr_missing_indicators", # nested training-only experiment
    "followup_03_compare_rerun",         # compares the fresh refit with the archive (needs stage 1)
]


def split_cells(text):
    cells, kind, buf = [], None, []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind is not None and "".join(buf).strip():
                cells.append((kind, buf))
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
            continue
        buf.append(line)
    if kind is not None and "".join(buf).strip():
        cells.append((kind, buf))
    out = []
    for kind, lines in cells:
        if kind == "markdown":
            out.append(nbformat.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines).strip()))
        else:
            out.append(nbformat.v4.new_code_cell("\n".join(lines).strip("\n")))
    return out


# The Colab/Jupyter notebook is built from its own source and executed from the notebooks/ folder, as a reader
# opening it in local Jupyter would. Its outputs go to outputs/notebook_fresh_run/.
SPECIAL = {"colab": ("colab_notebook_source", "Scania_APS_Colab", NB_DIR)}


def build(stage, execute=True):
    source, out_name, exec_dir = SPECIAL.get(stage, (stage, stage, ROOT))
    nb = nbformat.v4.new_notebook()
    nb.cells = split_cells((ROOT / "src" / f"{source}.py").read_text(encoding="utf-8"))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["colab"] = {"provenance": []} if stage == "colab" else nb.metadata.get("colab", {})
    if not nb.metadata["colab"]:
        del nb.metadata["colab"]
    if execute:
        exec_dir.mkdir(exist_ok=True)
        ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(exec_dir)}})
    NB_DIR.mkdir(exist_ok=True)
    path = NB_DIR / f"{out_name}.ipynb"
    nbformat.write(nb, path)
    print("Wrote", path)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for st in (args or STAGES):
        build(st, execute="--no-exec" not in sys.argv)
