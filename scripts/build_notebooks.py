"""Turn the percent-format sources in notebooks/py/*.py into .ipynb files
and execute them so the notebooks on GitHub show every output.

    python -m scripts.build_notebooks            # build + execute all
    python -m scripts.build_notebooks --no-exec  # build only
"""
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "py"
OUT = ROOT / "notebooks"


def parse(text: str):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(buf).strip("\n")
        if kind == "md":
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(body))
        elif body.strip():
            cells.append(nbformat.v4.new_code_cell(body))

    for line in text.splitlines():
        if line.startswith("# %% [markdown]"):
            flush(); kind, buf = "md", []
        elif line.startswith("# %%"):
            flush(); kind, buf = "code", []
        else:
            buf.append(line)
    flush()
    return cells


def build(execute: bool = True, only=None):
    for src in sorted(SRC.glob("*.py")):
        if only and only not in src.stem:
            continue
        nb = nbformat.v4.new_notebook()
        nb.cells = parse(src.read_text())
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        out = OUT / f"{src.stem}.ipynb"
        if execute:
            print(f"executing {src.stem} ...", flush=True)
            ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(OUT)}})
        nbformat.write(nb, out)
        print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    only = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
    build(execute="--no-exec" not in sys.argv, only=only)
