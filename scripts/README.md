# Validation scripts

Run from the repository root in the intended environment:

```bash
python -m pip install -e '.[notebook,test]'
python scripts/validate_notebook.py --backend networkx
python scripts/validate_results.py --results-dir results/reproduction-check
```

All validators launch fresh kernels bound to their own Python executable and set
the kernel working directory to the repository root. They write separate executed
copies; source notebooks change only when explicitly chosen with `--output`.

## Graph walkthrough

`validate_notebook.py --backend auto|networkx|cugraph` defaults to `networkx`.
`--output PATH` chooses the executed notebook; the default is
`build/validation/visualize-<backend>.ipynb`. Forced GPU execution checks native
cuGraph objects, device allocations, CUDA synchronization, and an ego operation.

## Archived results

`validate_results.py` accepts `--output PATH`, `--results-dir PATH`, and
`--forecasts-dir PATH`. Defaults are the executed notebook and summary CSV under
`build/validation`, with figures and tables under `build/reproduced-results`.
Use a fresh results directory to exclude obsolete outputs. Expect seven PDF/600
dpi PNG pairs, a verified `figure_exports.csv`, and 25 table CSVs. No PyTorch or
GPU is needed.

## Training checks

```bash
python -m pip install -e '.[training,notebook,test]'
python scripts/validate_training.py --all --device cpu
# With CUDA-enabled PyTorch:
python scripts/validate_training.py --all --device cuda
```

Models run Dense, LSTM, GCN Conv, GraphSAGE, ASTGCN, Graph-ARI/Graph WaveNet, then
TCN. Each validation copy uses one epoch and two batches per split, complete
model/data dimensions, historical/test inference, future forecasts, checkpoint
reload, and CSV exports. Source notebooks retain full presets. This proves
execution, not forecast quality; there is no full-training CLI flag.

| Option | Meaning | Default |
| --- | --- | --- |
| `--model` | One canonical model identifier; exclusive with `--all` | `gcn_conv` |
| `--device` | auto, cpu, cuda | auto |
| `--level` | municipality, state, national | state |
| `--context` | H, MOH | H |
| `--horizon` | 1, 2, 4, 8, 12 | 12 |
| `--output` | One executed notebook; incompatible with --all | Under output directory |
| `--output-dir` | Executed notebooks and summary.csv | build/validation/state-h12-DEVICE |
| `--runs-dir` | Checkpoint/CSV parent | Timestamped build/training-validation/DEVICE directory |

Choose explicit output directories for non-State/H12 overrides; source filenames
and default validation-directory names retain state_h12.

## Package tests and builds

```bash
python -m pytest tests -q
# Require a usable RAPIDS GPU stack:
GRAPHARI_TEST_GPU=1 python -m pytest tests -q
python -m build
```

Optional training cases skip when training dependencies are absent. GPU cases can
skip without a usable stack unless GPU checks are required explicitly. Inspect
skip counts before interpreting coverage.

Local distributions go under `dist/`; these commands do not publish. The wheel
contains package inputs but excludes the saved archive. The source archive
includes documentation, notebooks, scripts, tests, and saved forecasts.

[Reader guide](../docs/README.md) · [Notebooks](../notebooks/README.md) ·
[Reproducibility](../docs/reproducibility.md)
