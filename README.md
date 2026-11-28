# Graph-ARI

Graph-ARI (`graphari`) provides weekly mortality and climate data for Mexico,
municipal graphs, and seven neural networks behind one training API. Explore
2,478 municipalities, train at municipality/state/national level, or reproduce
the supplied forecast comparisons without training a model.

**Start here:** [Reader guide](docs/README.md) ·
[API reference](docs/api/README.md) · [Notebook index](notebooks/README.md)

## Choose a reading path

| I want to… | Read | Run |
| --- | --- | --- |
| Understand the data and graphs | [Data and graphs](docs/data-and-graphs.md) | [Visualize](notebooks/visualize.ipynb) |
| Train and use a neural network | [Training](docs/training.md) | [Seven model notebooks](notebooks/README.md) |
| Reproduce manuscript tables and figures | [Reproducibility](docs/reproducibility.md) | [Saved results](notebooks/reproduce_results.ipynb) |

For a first visit, follow the [six chapters in order](docs/README.md#chapters).

## Install this checkout

The features documented here are implemented in this checkout. Its version
remains `1.0.0`; the published package with that version may have an earlier API.
Install the checkout to use these examples:

```bash
git clone https://github.com/AlessandroMilan/Graph-ARI.git
cd Graph-ARI
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook]'
```

Python 3.10+ supports the base package. Python 3.12 is the tested environment.
The base installation works on CPU without PyTorch or NVIDIA libraries. See
[getting started](docs/getting-started.md) for Windows activation, training,
optional GPU support, and interactive JupyterLab installation. The `notebook`
extra supplies execution tools; it does not install JupyterLab.

## A first graph

```python
import graphari as ga

graph = ga.build_graph(week="2025/53", backend="networkx")
features, municipality_ids = ga.get_node_feature_matrix(graph)
edge_index = ga.get_edge_index(graph, municipality_ids)
print(graph.number_of_nodes(), graph.number_of_edges())  # 2478 7203
print(features.shape, edge_index.shape)                  # (2478, 5) (2, 14406)
```

The [Graph wrapper](docs/api/graphs.md#graph) supports inspection, subgraphs,
ego networks, and conversion. Native NVIDIA cuGraph topology is optional;
NetworkX supplies the CPU backend. PyTorch training devices are independent
of graph-backend selection.

## A first forecast

Install the [training dependencies](docs/getting-started.md#training). Then all
seven models use the same interface:

```python
import graphari as ga

options = ga.LoadDefaults("GCN Conv", "State", "H", 12)
model = ga.Forecaster(**options).fit()
print(model.forecast())  # 12 future leads × 32 states
print(model.evaluate())  # Held-out consensus metrics, rounded to 2 decimals.
```

This preset allows up to 250 epochs. Begin with a
[short training check](docs/training.md#start-with-a-short-run) before a full run.
H includes weather; MOH omits it. Available models are Dense, LSTM, GCN Conv,
GraphSAGE, ASTGCN, Graph-ARI (Graph WaveNet), and TCN.

## Reproduce saved results

From the repository root after installing `.[notebook]`:

```bash
python scripts/validate_results.py --results-dir results/reproducibility-reader
```

This scores the [210 saved forecasts](forecasts/README.md), verifies all 30
observation tables against bundled data, and generates numerical tables plus
seven PDF/600 dpi PNG figures. It needs neither training dependencies nor a GPU.
The [reproducibility chapter](docs/reproducibility.md) maps outputs to manuscript
tables and figures and explains comparison rules and limitations.

## Repository map

| Directory | Contents |
| --- | --- |
| [docs](docs/README.md) | Ordered guide and public API reference |
| [graphari](graphari/) | Package and [bundled input CSVs](graphari/data/README.md) |
| [notebooks](notebooks/README.md) | Data walkthrough, results reproduction, seven training notebooks |
| [forecasts](forecasts/README.md) | 240 original CSVs: 210 forecasts and 30 observations, about 953 MB |
| [scripts](scripts/README.md) | Fresh-kernel notebook validators |
| [tests](tests/) | Data, backend, training, evaluation, and reporting checks |

Training inputs ship with the wheel. Saved forecasts, guides, and notebooks are
available in the repository and source distribution. Generated results and local
build artifacts are ignored by Git.

See [validation commands](scripts/README.md) and the tested
[CUDA training environment](requirements-training-cu129.txt).
Report problems through [GitHub Issues](https://github.com/AlessandroMilan/Graph-ARI/issues).
Code is licensed under [GPL-3.0-or-later](LICENSE).
