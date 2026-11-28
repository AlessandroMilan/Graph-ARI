# 2. Data and graphs

Prerequisite: [base installation](getting-started.md). These examples run on CPU.
Add the notebook extra for the [visual walkthrough](../notebooks/visualize.ipynb).

## Input data

The package supplies 1,201 weekly labels from `2003/01` to `2025/53`, 2,478
municipalities, and an undirected weighted topology. Preserve five-character
CVEGEO identifiers and leading zeros. The [data dictionary](../graphari/data/README.md)
describes every CSV and its role.

```python
import graphari as ga

weeks = ga.available_epiweeks()
assert (len(weeks), weeks[0], weeks[-1]) == (1201, "2003/01", "2025/53")
print(ga.available_feature_tables())
tables = ga.load_feature_tables(start_week="2025/01", end_week="2025/53")
assert tables["2m_mean_temperature"].shape == (53, 2478)
```

The graph feature order is dewpoint, temperature, humidity, precipitation, wind.
Training H uses four weather channels and excludes dewpoint. MOH excludes weather
but retains mortality, static, calendar, and regime inputs.

Loaders normalize identifiers, reject duplicate labels or mismatched municipality
sets, and explicitly reorder matching columns. Los Cabos and Loreto use `03004`
and `03005`; `03008` and `03009` are not aliases.

## A weekly graph

```python
graph = ga.build_graph(week="2025/53", backend="networkx")
assert (len(graph), graph.number_of_edges()) == (2478, 7203)
print(graph.nodes["03004"])
neighbor = next(graph.neighbors("03004"))
print(graph.edges["03004", neighbor]["weight"])

graphs = ga.build_graphs(weeks=["2024/29", "2024/30"], backend="networkx")
assert "24059" not in graphs["2024/29"]
assert "24059" in graphs["2024/30"]
```

Nodes contain identifiers, municipality/state names, population, coordinates,
climate, mortality, and `exists=True`. Creation weeks are read from metadata
to filter snapshots and are not retained as node attributes. Edge weights are supplied
distances; training later transforms them to Gaussian similarities.
Weekly builders filter municipalities by creation week. Training instead uses
fixed node dimensions and topology across time.

Request a few weeks first: `build_graphs()` without date selection builds all
1,201 snapshots and uses substantially more memory.

## Backend selection and inspection

| Backend | Behavior |
| --- | --- |
| `networkx` | Explicit CPU execution |
| `cugraph` | Require successful native GPU initialization |
| `auto` | Prefer GPU, otherwise CPU; warn on a broken installed GPU stack |

Inspect `graph.backend` and `graph.backend_graph`. On GPU, topology, ego extraction,
and induced subgraphs use cuGraph; descriptive attributes and plotting stay on
CPU. Native integer IDs correspond to wrapper municipality order. Data and
operation errors do not trigger a silent backend switch.

```python
ego = ga.ego_graph(graph, "24028", radius=1)
jalisco = graph.subgraph(
    n for n, attrs in graph.nodes(data=True) if attrs["cve_ent"] == "14"
)
assert len(jalisco) == 125
independent = jalisco.copy()
networkx_graph = graph.to_networkx()
```

Subgraphs and copies preserve metadata, attributes, isolates, and parent node
order as independent snapshots. Unknown subgraph selections are ignored. Ego
radius measures unweighted hops. Node/edge attributes are read-only; treat
`backend_graph` as read-only too. Use explicit `to_networkx()` conversion for
integrations requiring the wider NetworkX API.

## NumPy tensors and feature selection

```python
features, municipality_ids = ga.get_node_feature_matrix(graph)
edge_index = ga.get_edge_index(graph, municipality_ids)
assert features.shape == (2478, 5)
assert edge_index.shape == (2, 14406)
assert str(edge_index.dtype) == "int64"

subset = ga.build_graph(
    feature_files=["2m_mean_temperature", "total_precipitation"],
    week="2025/53", backend="networkx",
)
assert ga.get_node_feature_matrix(subset)[0].shape == (2478, 2)
```

Rows follow returned municipality order; columns follow `graph.graph["feature_names"]`.
COO includes both directions of each undirected edge. Explicit node orders must
contain every node exactly once. Empty graphs produce `(0, n_features)` and
`(2, 0)` arrays. Filenames may omit `.csv`.

For raw mortality without private imports:

```python
from importlib.resources import files
import pandas as pd

with files("graphari").joinpath("data", "mortality_cases.csv").open() as stream:
    mortality = pd.read_csv(stream, index_col=0)
mortality.columns = mortality.columns.str.zfill(5)
assert mortality.shape == (1201, 2478)
```

For custom training inputs, follow the bundled schema and supply all four weather
files even for MOH. See [API contracts](api/graphs.md) and
[custom forecasting data](api/forecasting.md#load_forecasting_data).

[← Getting started](getting-started.md) · [Contents](README.md) · [Next: training →](training.md)
