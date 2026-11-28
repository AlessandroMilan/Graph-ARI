"""Execute model-specific training notebooks in fresh kernels.

Short validation copies use one epoch and two batches per split. All source
notebooks retain their full defaults. With --all, Graph WaveNet and TCN run last.
"""

import argparse
from datetime import datetime
from importlib.metadata import version
import os
from pathlib import Path
import sys
import time

from jupyter_client import KernelManager
from nbclient import NotebookClient
import nbformat
import pandas as pd


MODEL_ORDER = ("dense", "lstm", "gcn_conv", "graph_sage", "astgcn", "graph_wavenet", "tcn")


def execute_notebook(root, model, args, output, runs):
    source = root / "notebooks" / f"train_{model}_state_h12.ipynb"
    notebook = nbformat.read(source, as_version=4)
    parameters_found = False
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            if "parameters" in cell.metadata.get("tags", []):
                parameters_found = True
                cell.source += (
                    "\n\n# Short validation copy; source notebook keeps its full defaults.\n"
                    f"assert TRAINING_OPTIONS['model'] == {model!r}\n"
                    f"TRAINING_OPTIONS = ga.LoadDefaults(TRAINING_OPTIONS['model'], {args.level!r}, {args.context!r}, {args.horizon!r})\n"
                    "TRAINING_OPTIONS.update(max_epochs=1, max_train_batches=2, max_validation_batches=2,\n"
                    f"                        device={args.device!r}, graph_backend={'networkx' if args.device == 'cpu' else 'auto'!r})\n"
                    f"OUTPUT_DIR = Path({str(runs)!r})"
                )
    if not parameters_found:
        raise ValueError(f"Missing parameters cell in {source}.")

    stages = {1: "imports", 3: "parameters", 5: "data", 7: "training",
              9: "historical/test inference", 11: "forecast/reload", 13: "CSV export"}

    def progress(cell, cell_index, execute_reply):
        if cell.cell_type == "code" and execute_reply["content"]["status"] == "ok":
            print(f"  {model}: {stages.get(cell_index, 'cell')} passed", flush=True)

    manager = KernelManager(kernel_name="python3", transport="ipc" if os.name == "posix" else "tcp")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(notebook, km=manager, timeout=1800, allow_errors=False,
                            resources={"metadata": {"path": str(root)}}, record_timing=True,
                            on_cell_executed=progress)
    env = dict(os.environ, MPLBACKEND="module://matplotlib_inline.backend_inline",
               CUBLAS_WORKSPACE_CONFIG=":4096:8")
    started = time.perf_counter()
    try:
        client.execute(env=env)
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
        manager.cleanup_resources()
        output.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, output)
    elapsed = time.perf_counter() - started
    print(f"  {model}: all cells passed in {elapsed:.3f}s", flush=True)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            for item in cell.outputs:
                if item.output_type == "stream":
                    print(item.text, end="" if item.text.endswith("\n") else "\n", flush=True)
    return {"model": model, "level": args.level, "context": args.context, "horizon": args.horizon,
            "device": args.device, "status": "passed", "elapsed_seconds": round(elapsed, 3),
            "code_cells": sum(c.cell_type == "code" for c in notebook.cells),
            "notebook": str(output), "runs_directory": str(runs)}


def main():
    from graphari import available_models
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", choices=available_models())
    selection.add_argument("--all", action="store_true", help="Run all seven; Graph WaveNet and TCN last.")
    parser.add_argument("--output", type=Path, help="Executed notebook path for a single model.")
    parser.add_argument("--output-dir", type=Path, help="Directory for executed notebooks and summary CSV.")
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--level", choices=["municipality", "state", "national"], default="state")
    parser.add_argument("--context", choices=["H", "MOH"], default="H")
    parser.add_argument("--horizon", type=int, choices=[1, 2, 4, 8, 12], default=12)
    args = parser.parse_args()
    if args.all and args.output:
        parser.error("Use --output-dir with --all; --output selects one notebook file.")
    root = Path(__file__).resolve().parents[1]
    output_dir = (args.output_dir or root / "build" / "validation" / f"state-h12-{args.device}").resolve()
    runs = (args.runs_dir or root / "build" / "training-validation" / args.device /
            datetime.now().strftime("%Y%m%d-%H%M%S-%f")).resolve()
    models = MODEL_ORDER if args.all else (args.model or "gcn_conv",)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"PyTorch: {version('torch')}; PyG: {version('torch-geometric')}", flush=True)
    print(f"Validation order: {', '.join(models)}", flush=True)
    rows = []
    for index, model in enumerate(models, 1):
        output = (args.output or output_dir / f"train_{model}_state_h12.ipynb").resolve()
        model_runs = runs / model if args.all else runs
        print(f"[{index}/{len(models)}] {model}/{args.level}/{args.context}/{args.horizon} on {args.device}", flush=True)
        try:
            row = execute_notebook(root, model, args, output, model_runs)
        except Exception as exc:
            row = {"model": model, "level": args.level, "context": args.context, "horizon": args.horizon,
                   "device": args.device, "status": "failed", "notebook": str(output),
                   "runs_directory": str(model_runs), "error": f"{type(exc).__name__}: {exc}"}
            print(f"  {model}: FAILED; see {output}", flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output_dir / "summary.csv", index=False)
    failures = sum(row["status"] != "passed" for row in rows)
    print(f"Summary: {output_dir / 'summary.csv'}", flush=True)
    if failures:
        raise SystemExit(f"{failures} of {len(models)} notebook checks failed.")
    print(f"All {len(models)} notebook checks passed.", flush=True)


if __name__ == "__main__":
    main()
