"""Build and execute the Jupyter notebook from src/aps_analysis.py.

The script is the single source of truth. Cells are delimited by `# %%` (code) and `# %% [markdown]` (markdown).
Usage:  python build_notebook.py            # builds notebooks/aps_analysis.ipynb and executes it in place
        python build_notebook.py --no-exec  # build only
"""
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src" / "aps_analysis.py"
NB_DIR = ROOT / "notebooks"
NB_PATH = NB_DIR / "aps_analysis.ipynb"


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
    nb_cells = []
    for kind, lines in cells:
        if kind == "markdown":
            md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines).strip()
            nb_cells.append(nbformat.v4.new_markdown_cell(md))
        else:
            nb_cells.append(nbformat.v4.new_code_cell("\n".join(lines).strip("\n")))
    return nb_cells


def main():
    NB_DIR.mkdir(exist_ok=True)
    nb = nbformat.v4.new_notebook()
    nb.cells = split_cells(SRC.read_text(encoding="utf-8"))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if "--no-exec" not in sys.argv:
        # Executed with the project root as working directory so relative paths resolve.
        ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT)}})
    nbformat.write(nb, NB_PATH)
    print("Wrote", NB_PATH)


if __name__ == "__main__":
    main()
