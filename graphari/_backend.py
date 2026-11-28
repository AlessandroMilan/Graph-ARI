"""Lazy backend selection and a small, backend-independent graph interface."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from importlib import import_module
from types import MappingProxyType
import warnings

import numpy as np


def resolve_backend(backend: str) -> str:
    if backend not in {"auto", "cugraph", "networkx"}:
        raise ValueError("backend must be 'auto', 'cugraph', or 'networkx'.")
    if backend == "networkx":
        return backend
    try:
        import_module("cugraph")
        import_module("cudf")
        cp = import_module("cupy")
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA device is available")
        cp.zeros(1).sum().get()
        cp.cuda.get_current_stream().synchronize()
    except Exception as exc:
        if backend == "cugraph":
            raise RuntimeError(
                "cuGraph initialization failed. Install graphari[gpu-cu12] or "
                "graphari[gpu-cu13] using https://pypi.nvidia.com as an extra "
                "index, and check the NVIDIA driver and CUDA device. "
                f"Original error: {exc}"
            ) from exc
        if not (isinstance(exc, ModuleNotFoundError) and exc.name == "cugraph"):
            warnings.warn(
                f"cuGraph initialization failed; using NetworkX CPU backend: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
        return "networkx"
    return "cugraph"


class _NodeView(Mapping):
    def __init__(self, nodes):
        self._nodes = nodes

    def __getitem__(self, node):
        return MappingProxyType(self._nodes[node])

    def __iter__(self):
        return iter(self._nodes)

    def __len__(self):
        return len(self._nodes)

    def __call__(self, data=False):
        return list(self.items()) if data else list(self)


class _EdgeView(Mapping):
    def __init__(self, edges):
        self._edges = edges

    def __getitem__(self, edge):
        u, v = edge
        key = (u, v) if (u, v) in self._edges else (v, u)
        return MappingProxyType(self._edges[key])

    def __iter__(self):
        return iter(self._edges)

    def __len__(self):
        return len(self._edges)

    def __call__(self, data=False):
        if data:
            return [(u, v, self[u, v]) for u, v in self]
        return list(self)


class Graph:
    """Weighted undirected snapshot with read-only node and edge attributes.

    Supports inspection, neighbors, induced subgraphs, copies, and conversion;
    it is not a full NetworkX graph. Treat ``backend_graph`` as read-only.
    CVEGEO strings and descriptive attributes remain on the host. GPU topology
    uses deterministic integer IDs corresponding to ``list(graph.nodes)``.
    """

    def __init__(self, nodes, edges, metadata=None, *, backend="auto"):
        self.backend = resolve_backend(backend) if backend == "auto" else backend
        if self.backend not in {"cugraph", "networkx"}:
            raise ValueError("backend must be 'auto', 'cugraph', or 'networkx'.")
        self.graph = deepcopy(metadata or {})
        self._nodes = {node: deepcopy(dict(attrs)) for node, attrs in nodes}
        self._order = list(self._nodes)
        self._ids = {node: i for i, node in enumerate(self._order)}
        self._edges = {}
        self._neighbors = {node: [] for node in self._order}
        for u, v, weight in edges:
            if u not in self._nodes or v not in self._nodes:
                raise ValueError(f"Edge endpoint is absent from nodes: {(u, v)}")
            if u == v:
                raise ValueError("Graph-ARI topology does not support self loops.")
            if self._ids[u] > self._ids[v]:
                u, v = v, u
            if (u, v) in self._edges:
                raise ValueError(f"Duplicate undirected edge: {(u, v)}")
            self._edges[u, v] = {"weight": float(weight)}
            self._neighbors[u].append(v)
            self._neighbors[v].append(u)
        self.nodes = _NodeView(self._nodes)
        self.edges = _EdgeView(self._edges)
        self.backend_graph = self._make_native()

    def _make_native(self):
        if self.backend == "networkx":
            return self.to_networkx()
        cg = import_module("cugraph")
        cudf = import_module("cudf")
        graph = cg.Graph(directed=False)
        frame = cudf.DataFrame({
            "src": np.array([self._ids[u] for u, _ in self._edges], dtype=np.int32),
            "dst": np.array([self._ids[v] for _, v in self._edges], dtype=np.int32),
            "weight": np.array([a["weight"] for a in self._edges.values()], dtype=np.float64),
        })
        graph.from_cudf_edgelist(
            frame, source="src", destination="dst", edge_attr="weight",
            renumber=False, vertices=cudf.Series(np.arange(len(self), dtype=np.int32)),
        )
        return graph

    def __contains__(self, node):
        return node in self._nodes

    def __iter__(self):
        return iter(self._nodes)

    def __len__(self):
        return len(self._nodes)

    def number_of_nodes(self):
        return len(self)

    def number_of_edges(self):
        return len(self._edges)

    def neighbors(self, node):
        if node not in self:
            raise KeyError(node)
        return iter(self._neighbors[node])

    def to_networkx(self):
        """Return an independent CPU graph with original CVEGEO identifiers."""
        nx = import_module("networkx")
        graph = nx.Graph()
        graph.graph.update(deepcopy(self.graph))
        graph.add_nodes_from((n, deepcopy(a)) for n, a in self._nodes.items())
        graph.add_edges_from((u, v, deepcopy(a)) for (u, v), a in self._edges.items())
        return graph

    def _subset(self, selected, edges=None):
        selected = set(selected)
        if edges is None:
            edges = [(u, v, a["weight"]) for (u, v), a in self._edges.items()
                     if u in selected and v in selected]
        return Graph(
            [(n, a) for n, a in self._nodes.items() if n in selected],
            edges, self.graph, backend=self.backend,
        )

    def _gpu_edge_rows(self, native):
        # cuGraph returns None for an induced subgraph with no edges.
        if native is None:
            return []
        frame = native.view_edge_list().to_pandas()
        edges = {}
        for u, v, weight in zip(frame["src"], frame["dst"], frame["weight"]):
            i, j = sorted((int(u), int(v)))
            edges[i, j] = float(weight)
        return [(self._order[i], self._order[j], weight)
                for (i, j), weight in sorted(edges.items())]

    def subgraph(self, nodes):
        """Return an independent induced snapshot, preserving parent order."""
        selected = set(nodes) & self._nodes.keys()
        if self.backend == "cugraph" and selected and self._edges:
            cg = import_module("cugraph")
            cudf = import_module("cudf")
            native, _ = cg.induced_subgraph(
                self.backend_graph,
                cudf.Series([self._ids[n] for n in self._order if n in selected], dtype="int32"),
            )
            # Use GPU-computed edges, while retaining selected isolated nodes.
            return self._subset(selected, self._gpu_edge_rows(native))
        if self.backend == "networkx":
            native = self.backend_graph.subgraph(selected)
            edges = [(u, v, a["weight"]) for u, v, a in native.edges(data=True)]
            return self._subset(selected, edges)
        return self._subset(selected)

    def copy(self):
        return self._subset(self._order)


def ego_graph(graph: Graph, node: str, radius: int = 1) -> Graph:
    """Return the induced neighborhood within an unweighted hop radius."""
    if node not in graph:
        raise KeyError(node)
    if not isinstance(radius, int) or isinstance(radius, bool) or radius < 0:
        raise ValueError("radius must be a non-negative integer.")
    if graph.backend == "cugraph" and radius > 0 and graph._neighbors[node]:
        cg = import_module("cugraph")
        native = cg.ego_graph(graph.backend_graph, graph._ids[node], radius=radius)
        ids = native.nodes().to_numpy()
        selected = {graph._order[int(i)] for i in ids} | {node}
        return graph._subset(selected, graph._gpu_edge_rows(native))
    elif graph.backend == "networkx":
        nx = import_module("networkx")
        native = nx.ego_graph(graph.backend_graph, node, radius=radius)
        edges = [(u, v, a["weight"]) for u, v, a in native.edges(data=True)]
        return graph._subset(native.nodes, edges)
    else:
        selected = {node}
    return graph._subset(selected)
