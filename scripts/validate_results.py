"""Execute the archived-forecast reproducibility notebook in a fresh CPU kernel.

From the repository root::

    python scripts/validate_results.py
    python scripts/validate_results.py --output notebooks/reproduce_results.ipynb

The forecast CSV archive is needed, but PyTorch and CUDA are not required.
PNG figures are rendered at 600 dpi and verified by the notebook; their formats,
pixel dimensions, and measured resolution are recorded in figure_exports.csv.
"""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import sys
import time

from jupyter_client import KernelManager
from nbclient import NotebookClient
import nbformat
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Executed notebook destination.")
    parser.add_argument("--results-dir", type=Path, help="Directory for tables and figures.")
    parser.add_argument("--forecasts-dir", type=Path, help="Optional alternative forecast archive.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = (args.output or root / "build" / "validation" / "reproduce_results.ipynb").resolve()
    results = (args.results_dir or root / "build" / "reproduced-results").resolve()
    notebook = nbformat.read(root / "notebooks" / "reproduce_results.ipynb", as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    def progress(cell, cell_index, execute_reply):
        if cell.cell_type == "code" and execute_reply["content"]["status"] == "ok":
            print(f"  Cell {cell_index + 1}: passed", flush=True)

    manager = KernelManager(kernel_name="python3", transport="ipc" if os.name == "posix" else "tcp")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(
        notebook, km=manager, timeout=1800, allow_errors=False,
        resources={"metadata": {"path": str(root)}}, record_timing=True,
        on_cell_executed=progress,
    )
    env = dict(os.environ, GRAPHARI_RESULTS_DIR=str(results),
               MPLBACKEND="module://matplotlib_inline.backend_inline")
    if args.forecasts_dir:
        env["GRAPHARI_FORECASTS_DIR"] = str(args.forecasts_dir.resolve())
    started = time.perf_counter()
    status = "failed"
    png_figures = 0
    try:
        client.execute(env=env)
        png_figures = len(pd.read_csv(results / "figure_exports.csv"))
        status = "passed"
    finally:
        elapsed = time.perf_counter() - started
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
        manager.cleanup_resources()
        output.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, output)
        pd.DataFrame([{
            "notebook": str(output), "status": status,
            "elapsed_seconds": round(elapsed, 3),
            "code_cells": sum(c.cell_type == "code" for c in notebook.cells),
            "results_directory": str(results),
            "png_figures": png_figures, "png_dpi": 600,
        }]).to_csv(output.with_suffix(".csv"), index=False)
        print(f"Notebook: {output}; status: {status}; elapsed: {elapsed:.3f}s", flush=True)
    for name in ("graphari", "numpy", "pandas", "matplotlib", "pillow", "nbclient"):
        try:
            print(f"{name}: {version(name)}")
        except PackageNotFoundError:
            pass
    print(f"Tables and figures: {results}")
    print(f"Verified PNG exports: {png_figures} at 600 dpi; report: {results / 'figure_exports.csv'}")


if __name__ == "__main__":
    main()
