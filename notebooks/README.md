# Notebook guide

[Documentation](../docs/README.md) · [Reproducibility guide](../docs/reproducibility.md) · [API reference](../docs/api/README.md)

Start with the data walkthrough, reproduce saved results, then train the models
you want to use. All notebooks use inputs supplied with Graph-ARI. Saved-result
analysis requires the repository's forecast archive; new training uses the
training tables bundled with the installed package.

| Order | Notebook | Purpose |
| --- | --- | --- |
| 1 | [visualize.ipynb](visualize.ipynb) | Inspect data, build CPU/GPU graphs, and plot local and regional networks |
| 2 | [reproduce_results.ipynb](reproduce_results.ipynb) | Audit 210 saved forecasts and generate result tables and seven publication figures |
| 3 | [train_dense_state_h12.ipynb](train_dense_state_h12.ipynb) | Train Dense |
| 4 | [train_lstm_state_h12.ipynb](train_lstm_state_h12.ipynb) | Train LSTM |
| 5 | [train_gcn_conv_state_h12.ipynb](train_gcn_conv_state_h12.ipynb) | Train GCN Conv |
| 6 | [train_graph_sage_state_h12.ipynb](train_graph_sage_state_h12.ipynb) | Train GraphSAGE |
| 7 | [train_astgcn_state_h12.ipynb](train_astgcn_state_h12.ipynb) | Train ASTGCN |
| 8 | [train_graph_wavenet_state_h12.ipynb](train_graph_wavenet_state_h12.ipynb) | Train Graph-ARI (Graph WaveNet) |
| 9 | [train_tcn_state_h12.ipynb](train_tcn_state_h12.ipynb) | Train TCN |

## Install and run

From the Graph-ARI repository root:

```bash
# Graph exploration and saved-result analysis:
python -m pip install -e '.[notebook]'
python scripts/validate_notebook.py --backend networkx
python scripts/validate_results.py

# Short training checks in fresh kernels, following the order above:
python -m pip install -e '.[training,notebook]'
python scripts/validate_training.py --all --device cpu
```

The scripts use the Python environment that launches them. GPU graph execution
requires the appropriate RAPIDS extra and `--backend cugraph`; GPU training
requires a CUDA-enabled PyTorch installation and `--device cuda`. Graph backend
selection and the training device are independent. See the
[documentation](../docs/README.md) for installation instructions.

For an interactive interface, install JupyterLab separately in the same
environment and select that environment's kernel. The `notebook` extra includes
execution dependencies but does not install JupyterLab.

## What to expect

Every training notebook starts with `ga.LoadDefaults(model, "State", "H", 12)`:
state-level supervision, weather-inclusive inputs, and a twelve-week horizon.
It loads the bundled data, trains, evaluates historical and isolated test
forecasts, verifies checkpoint reloads, and exports state/national results.
The preset permits 250 epochs with early stopping and all batches. Edit the
returned settings dictionary before training to change the configuration.

`validate_training.py` executes separate short copies using one epoch and two
batches per split. Graph-ARI (Graph WaveNet) and TCN run last. These execution
checks do not establish forecast quality, and they do not change source
notebook settings. A single model can be checked with
`python scripts/validate_training.py --model gcn_conv --device cpu`.

Training writes `best_model.pt`, `history.csv`, predictions, observations,
overlap support, future forecasts, and metrics. Interactive training defaults
to a timestamped directory under `graphari_runs/`, relative to the kernel's
working directory. Validators use directories beneath `build/` and save
executed notebook copies plus CSV summaries.

Saved-result reproduction runs without Torch or CUDA and does not start
training. It writes 25 table CSVs, seven PDF/PNG figure pairs, and PNG checks.
Use a fresh `--results-dir` to avoid retaining obsolete outputs. In interactive
sessions, `GRAPHARI_RESULTS_DIR` can set an absolute output location and
`GRAPHARI_FORECASTS_DIR` can select an alternative archive.

New training results can differ from the archived comparisons. The original
checkpoints and per-origin forecasts are absent, and historical export
rounding differs from current continuous predictions. Read the
[reproducibility guide](../docs/reproducibility.md) before comparing scores.
