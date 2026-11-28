"""Execute the walkthrough in a fresh kernel using this Python environment.

Example (from the package root)::

    python scripts/validate_notebook.py --backend networkx
    python scripts/validate_notebook.py --backend cugraph --output notebooks/visualize.ipynb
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=["networkx", "cugraph"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / "notebooks" / "visualize.ipynb"
    output = args.output or root / "build" / "validation" / f"visualize-{args.backend}.ipynb"
    output = output.resolve()
    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    # Avoid a globally registered kernel pointing to another Python installation.
    manager = KernelManager(kernel_name="python3", transport="ipc" if os.name == "posix" else "tcp")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(
        notebook, km=manager, timeout=600, allow_errors=False,
        resources={"metadata": {"path": str(root)}}, record_timing=True,
    )
    env = dict(os.environ, GRAPHARI_BACKEND=args.backend, MPLBACKEND="module://matplotlib_inline.backend_inline")
    start = time.perf_counter()
    try:
        client.execute(env=env)
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
        manager.cleanup_resources()
    elapsed = time.perf_counter() - start
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output)
    packages = {}
    for name in ["graphari", "networkx", "numpy", "pandas", "matplotlib", "nbclient",
                 "cugraph-cu12", "cudf-cu12", "cupy-cuda12x"]:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    streams = [o.text for cell in notebook.cells if cell.cell_type == "code"
               for o in cell.outputs if o.output_type == "stream"]
    print(f"Backend: {args.backend}; code cells: {sum(c.cell_type == 'code' for c in notebook.cells)}; "
          f"elapsed: {elapsed:.3f}s")
    print(f"Versions: {packages}")
    print(f"Executed notebook: {output}")
    for stream in streams:
        print(stream, end="" if stream.endswith("\n") else "\n")


if __name__ == "__main__":
    main()
