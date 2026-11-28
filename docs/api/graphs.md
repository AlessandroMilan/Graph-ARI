# Graph and data API

Prerequisite: the base package. Examples use `import graphari as ga`.
See [data and graphs](../data-and-graphs.md) for a complete walkthrough.

## available_feature_tables

```python
ga.available_feature_tables() -> list[str]
```

Returns sorted weekly climate CSV filenames, including `.csv`. Mortality,
metadata, calendar, and adjacency files are excluded. Discovery order is distinct
from the default graph feature order below.

## available_epiweeks

```python
ga.available_epiweeks() -> list[str]
```

Returns the default bundled feature calendar, normalized as `YYYY/WW`.
The supplied release contains 1,201 labels from `2003/01` through `2025/53`.

## load_feature_tables

```python
ga.load_feature_tables(*, feature_files=None, start_week=None,
                       end_week=None, weeks=None) -> dict[str, pandas.DataFrame]
```

- `feature_files`: iterable of filenames/paths; relative paths resolve inside
  package data. `.csv` is optional. Default order is dewpoint temperature,
  mean temperature, relative humidity, precipitation, wind speed.
- `start_week`, `end_week`: inclusive bounds, defaulting to `2003/01`, `2025/53`.
- `weeks`: explicit distinct available labels, retaining requested order;
  exclusive with start/end selection.

Dictionary keys are canonical filename stems. Frames are week × municipality,
with five-character CVEGEO columns. Matching municipality columns are reordered.
Numeric conversion coerces invalid cells and fills missing numeric cells with
zero; this does not fill missing municipality columns. Empty feature selections,
missing or duplicate dates, duplicate canonical names, mismatched week indices,
and missing/unexpected/duplicate municipality columns raise `ValueError`.
Missing files raise `FileNotFoundError`. Full default frame shape is `(1201, 2478)`.

## build_graph

```python
ga.build_graph(feature_files=None, week=None, *, backend="auto") -> ga.Graph
```

`week` is required and must be available. `feature_files` follows
`load_feature_tables`. Climate, mortality, and node metadata are aligned before
constructing the weighted undirected snapshot. Nodes appear on or after their
creation week. The latest snapshot has 2,478 nodes and 7,203 edges.

## build_graphs

```python
ga.build_graphs(feature_files=None, start_week=None, end_week=None,
                weeks=None, *, backend="auto") -> dict[str, ga.Graph]
```

Same inputs, date selection, attributes, and backend policy as the single
builder. Returns an ordered mapping of normalized week labels to independent
snapshots. Input tables/topology load once per call. With no date selection it
builds all 1,201 weeks; choose a short interval first to limit memory use.

### Backend policy

`backend` is keyword-only on both builders. `networkx` forces CPU; `cugraph`
requires successful GPU initialization; `auto` prefers GPU and otherwise CPU.
Missing cuGraph is quiet in auto mode; failure of an installed GPU stack warns
with the reason. Forced GPU failure raises `RuntimeError` with installation
advice. Invalid backends and inconsistent data raise `ValueError`; data and
operation failures propagate rather than silently switching backends.

Native GPU topology is built directly from cuDF edges with all active vertices,
including isolates. Integer IDs follow wrapper node order. Descriptive attributes
and NumPy helper outputs remain on CPU.

## Graph

```python
ga.Graph(nodes, edges, metadata=None, *, backend="auto")
```

Normally obtain instances from the builders. For explicit construction, `nodes`
is an iterable of `(identifier, attributes)` pairs, `edges` contains
`(source, destination, numeric_weight)` triples, and `metadata` is a dictionary.
Self loops, duplicate undirected edges, and absent endpoints raise `ValueError`.
Node attributes and metadata are copied. Prefer builders for validated bundled
schemas and actionable forced-GPU initialization checks.

| Inspection or operation | Return/behavior |
| --- | --- |
| `node in G`, `iter(G)`, `len(G)` | Membership, ordered node iterator, node count |
| `G.nodes`, `G.nodes()` | Read-only node mapping view; ordered identifier list |
| `G.nodes(data=True)`, `G.nodes[node]` | Node/attribute pairs; read-only attribute mapping |
| `G.edges`, `G.edges()` | Edge mapping view; undirected edge list |
| `G.edges(data=True)`, `G.edges[u, v]` | Edge/attribute triples; weight mapping in either endpoint order |
| `G.neighbors(node)` | Neighbor iterator; absent node raises KeyError |
| `G.number_of_nodes()`, `G.number_of_edges()` | Integer counts; each undirected edge counted once |
| `G.graph` | Graph metadata dictionary |
| `G.backend`, `G.backend_graph` | Selected backend string and native graph object |
| `G.subgraph(nodes)` | Independent induced Graph; unknown nodes ignored |
| `G.copy()` | Independent Graph snapshot |
| `G.to_networkx()` | Independent CPU NetworkX Graph with original string IDs |

Subgraphs/copies retain metadata, attributes, isolates, backend, and parent node
order. Graph metadata includes epidemiological_week, feature_names,
exogenous_variables, endogenous_variables, static_attributes, and node_attributes.
Climate features are exogenous; mortality_cases is endogenous. Existing nodes
have `exists=True`. Treat `backend_graph` as read-only to keep inspection data
consistent. General NetworkX mutation/algorithm methods are not provided.

## ego_graph

```python
ga.ego_graph(graph, node, radius=1) -> ga.Graph
```

Returns an independent induced neighborhood within an unweighted hop radius,
preserving metadata and attributes. Radius must be a nonnegative integer;
zero returns the center only. Missing center raises `KeyError`; invalid radius
raises `ValueError`. GPU extraction uses cuGraph when a nontrivial neighborhood
exists. Backend operation failures propagate.

## get_node_feature_matrix

```python
ga.get_node_feature_matrix(G) -> tuple[numpy.ndarray, list[str]]
```

Returns floating-point `X` and municipality order. `X.shape` is
`(number_of_nodes, number_of_features)`. Columns follow `G.graph['feature_names']`.
Empty graphs produce `(0, n_features)`. Both backends return host NumPy arrays.

## get_edge_index

```python
ga.get_edge_index(G, node_order=None) -> numpy.ndarray
```

Returns int64 COO indices of shape `(2, 2 * number_of_edges)` with both directions
of each undirected edge. Default order is wrapper node order. Explicit order must
contain every node exactly once, otherwise `ValueError`. Empty graphs return
`(2, 0)`. Indices correspond to feature-matrix rows when using its returned order.

[← API contents](README.md) · [Forecasting →](forecasting.md)
