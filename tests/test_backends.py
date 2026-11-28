"""Backend parity, GPU execution, and the wrapper's supported interface."""

import importlib
import os
from unittest.mock import patch

import numpy as np
import pytest

import graphari as ga
from graphari._backend import resolve_backend


@pytest.fixture(params=["networkx", "cugraph"])
def backend(request):
    if request.param == "cugraph":
        try:
            resolve_backend("cugraph")
        except RuntimeError:
            if os.environ.get("GRAPHARI_TEST_GPU") == "1":
                raise
            pytest.skip("cuGraph and a CUDA device are required")
    return request.param


@pytest.fixture
def small_graph(backend):
    return ga.Graph(
        [("03004", {"x": 1.0}), ("03005", {"x": 2.0}),
         ("01001", {"x": 3.0}), ("01002", {"x": 4.0})],
        [("03004", "03005", 1.25), ("03005", "01001", 2.5)],
        {"feature_names": ["x"], "nested": ["original"]}, backend=backend,
    )


def test_wrapper_and_native_topology(small_graph):
    g = small_graph
    assert list(g.nodes) == ["03004", "03005", "01001", "01002"]
    assert list(g.neighbors("03005")) == ["03004", "01001"]
    assert g.edges["03005", "03004"]["weight"] == 1.25
    assert g.number_of_nodes() == 4 and g.number_of_edges() == 2
    native = g.backend_graph
    if g.backend == "cugraph":
        import cugraph
        assert isinstance(native, cugraph.Graph)
        assert native.number_of_nodes() == 4
        frame = native.view_edge_list().to_pandas()
        observed = {tuple(sorted((int(u), int(v)))): float(w)
                    for u, v, w in zip(frame.src, frame.dst, frame.weight)}
        assert observed == {(0, 1): 1.25, (1, 2): 2.5}
    else:
        assert set(native) == set(g)
    with pytest.raises(TypeError):
        g.nodes["03004"]["x"] = 9
    with pytest.raises(KeyError):
        list(g.neighbors("missing"))


def test_subgraphs_and_ego_preserve_isolates(small_graph):
    g = small_graph
    sub = g.subgraph(["03005", "03004", "01002", "missing"])
    assert list(sub) == ["03004", "03005", "01002"]
    assert sub.number_of_edges() == 1
    assert sub.backend_graph.number_of_nodes() == 3
    assert set(ga.ego_graph(g, "03004")) == {"03004", "03005"}
    assert set(ga.ego_graph(g, "03004", radius=2)) == {"03004", "03005", "01001"}
    assert set(ga.ego_graph(g, "03004", radius=0)) == {"03004"}
    assert set(ga.ego_graph(g, "01002")) == {"01002"}
    assert sub.graph == g.graph
    assert sub.nodes["03004"] == g.nodes["03004"]


def test_empty_and_edgeless_subgraphs(small_graph):
    for selected in [[], ["01002"], ["03004", "01002"]]:
        g = small_graph.subgraph(selected)
        assert list(g) == selected
        assert g.number_of_edges() == 0
        assert g.backend_graph.number_of_nodes() == len(selected)
        assert ga.get_node_feature_matrix(g)[0].shape == (len(selected), 1)
        assert ga.get_edge_index(g).shape == (2, 0)


def test_copy_and_conversion_are_independent(small_graph):
    g = small_graph
    copied = g.copy()
    copied.graph["nested"].append("copy")
    assert g.graph["nested"] == ["original"]
    assert copied.backend_graph is not g.backend_graph
    cpu = g.to_networkx()
    cpu.nodes["03004"]["x"] = -1
    cpu.graph["nested"].append("cpu")
    assert g.nodes["03004"]["x"] == 1.0
    assert g.graph["nested"] == ["original"]


def test_tensor_ordering(small_graph):
    g = small_graph
    x, order = ga.get_node_feature_matrix(g)
    np.testing.assert_array_equal(x[:, 0], [1, 2, 3, 4])
    np.testing.assert_array_equal(ga.get_edge_index(g), [[0, 1, 1, 2], [1, 0, 2, 1]])
    np.testing.assert_array_equal(
        ga.get_edge_index(g, order[::-1]), [[3, 2, 2, 1], [2, 3, 1, 2]],
    )
    with pytest.raises(ValueError, match="exactly once"):
        ga.get_edge_index(g, ["03004"] * 4)


@pytest.mark.parametrize("backend", ["auto", "cugraph"])
def test_missing_gpu_dependencies(backend):
    def unavailable(name):
        raise ModuleNotFoundError("No module named 'cugraph'", name="cugraph")
    with patch("graphari._backend.import_module", side_effect=unavailable):
        if backend == "auto":
            assert resolve_backend(backend) == "networkx"
        else:
            with pytest.raises(RuntimeError, match="cuGraph initialization failed"):
                resolve_backend(backend)


def test_broken_gpu_initialization_warns_and_cpu_never_imports_gpu():
    with patch("graphari._backend.import_module", side_effect=OSError("driver broken")):
        with pytest.warns(RuntimeWarning, match="driver broken"):
            assert resolve_backend("auto") == "networkx"
        assert resolve_backend("networkx") == "networkx"
    with pytest.raises(ValueError, match="backend"):
        resolve_backend("invalid")


def test_gpu_does_not_construct_networkx_graph():
    try:
        resolve_backend("cugraph")
    except RuntimeError:
        if os.environ.get("GRAPHARI_TEST_GPU") == "1":
            raise
        pytest.skip("GPU unavailable")
    import networkx as nx
    with patch.object(nx, "Graph", side_effect=AssertionError("CPU graph construction")):
        graph = ga.Graph([("01001", {}), ("01002", {})],
                         [("01001", "01002", 3.0)], backend="cugraph")
        assert ga.ego_graph(graph, "01001").backend == "cugraph"
        assert graph.subgraph(["01001", "01002"]).number_of_edges() == 1


@pytest.fixture(scope="module")
def weekly_parity():
    try:
        resolve_backend("cugraph")
    except RuntimeError:
        if os.environ.get("GRAPHARI_TEST_GPU") == "1":
            raise
        pytest.skip("GPU unavailable")
    weeks = ["2003/01", "2024/29", "2024/30", "2025/53"]
    return {b: ga.build_graphs(weeks=iter(weeks), backend=b)
            for b in ["networkx", "cugraph"]}


def test_bundled_cpu_gpu_parity(weekly_parity):
    for week, cpu in weekly_parity["networkx"].items():
        gpu = weekly_parity["cugraph"][week]
        assert list(cpu) == list(gpu)
        assert dict(cpu.nodes.items()) == dict(gpu.nodes.items())
        assert dict(cpu.edges.items()) == dict(gpu.edges.items())
        assert cpu.graph == gpu.graph
        np.testing.assert_array_equal(ga.get_node_feature_matrix(cpu)[0], ga.get_node_feature_matrix(gpu)[0])
        np.testing.assert_array_equal(ga.get_edge_index(cpu), ga.get_edge_index(gpu))
        assert gpu.backend_graph.number_of_nodes() == len(cpu)
        for graph in [cpu, gpu]:
            assert ("24059" in graph) == (week >= "2024/30")
        assert set(ga.ego_graph(cpu, "24028")) == set(ga.ego_graph(gpu, "24028"))
    cpu = weekly_parity["networkx"]["2025/53"]
    gpu = weekly_parity["cugraph"]["2025/53"]
    selected = [n for n, a in cpu.nodes(data=True) if a["cve_ent"] == "14"]
    a, b = cpu.subgraph(selected), gpu.subgraph(selected)
    assert len(a) == len(b) == 125
    assert dict(a.edges.items()) == dict(b.edges.items())


def test_custom_feature_subset_parity(weekly_parity):
    selected = ["2m_mean_temperature", "total_precipitation"]
    gpu = ga.build_graph(week="2025/53", feature_files=selected, backend="cugraph")
    cpu = ga.build_graph(week="2025/53", feature_files=selected, backend="networkx")
    assert gpu.graph["feature_names"] == cpu.graph["feature_names"] == selected
    np.testing.assert_array_equal(ga.get_node_feature_matrix(gpu)[0], ga.get_node_feature_matrix(cpu)[0])


def test_operation_errors_do_not_fall_back(small_graph):
    module = importlib.import_module(small_graph.backend)
    with patch.object(module, "ego_graph", side_effect=RuntimeError("algorithm failed")):
        with pytest.raises(RuntimeError, match="algorithm failed"):
            ga.ego_graph(small_graph, "03004")
    with pytest.raises(ValueError):
        ga.ego_graph(small_graph, "03004", radius=-1)
    with pytest.raises(KeyError):
        ga.ego_graph(small_graph, "missing")
