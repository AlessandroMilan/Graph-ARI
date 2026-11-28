"""Regression coverage for header corrections and strict municipality alignment."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import graphari as ga
from graphari._data import DATA_DIR, _align_columns, load_feature_table
from graphari._graph import _load_weighted_edges


@pytest.mark.parametrize("header", ["03004,03004", "3004,03004"])
def test_duplicate_raw_or_normalized_headers(tmp_path, header):
    path = tmp_path / "duplicate.csv"
    path.write_text(f"Date,{header}\n2025/53,1,2\n")
    with pytest.raises(ValueError, match="Duplicate normalized municipality"):
        load_feature_table(path, weeks=["2025/53"])


def test_duplicate_weeks(tmp_path):
    path = tmp_path / "weeks.csv"
    path.write_text("Date,03004\n2025/1,1\n2025/01,2\n")
    with pytest.raises(ValueError, match="Duplicate normalized epidemiological"):
        load_feature_table(path, weeks=["2025/01"])


def test_column_alignment_and_errors():
    frame = pd.DataFrame([[5, 4]], columns=["03005", "03004"])
    aligned = _align_columns(frame, ["03004", "03005"], "example")
    np.testing.assert_array_equal(aligned.to_numpy(), [[4, 5]])
    with pytest.raises(ValueError, match="missing=.*03006.*unexpected=.*03005"):
        _align_columns(frame, ["03004", "03006"], "example")


def test_feature_alignment_reorders_and_rejects_missing_columns(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("Date,03004,03005\n2025/53,4,5\n")
    b.write_text("Epidemiological_Week,03005,03004\n2025/53,50,40\n")
    tables = ga.load_feature_tables(feature_files=[a, b], weeks=iter(["2025/53"]))
    assert list(tables["b"].columns) == ["03004", "03005"]
    assert tables["b"].iloc[0].tolist() == [40, 50]
    b.write_text("Date,03004,03008\n2025/53,40,80\n")
    with pytest.raises(ValueError, match="Municipality columns do not match"):
        ga.load_feature_tables(feature_files=[a, b], weeks=["2025/53"])


def test_graph_rejects_topology_or_mortality_mismatch():
    features = ga.load_feature_tables(weeks=["2025/53"])
    mortality = load_feature_table(DATA_DIR / "mortality_cases.csv", weeks=["2025/53"])
    with patch("graphari._graph.load_feature_tables", return_value=features):
        with patch("graphari._graph.load_feature_table", return_value=mortality.drop(columns="03004")):
            with pytest.raises(ValueError, match="missing=.*03004"):
                ga.build_graph(week="2025/53", backend="networkx")
    bad = {name: frame.drop(columns="03004") for name, frame in features.items()}
    with patch("graphari._graph.load_feature_tables", return_value=bad):
        with patch("graphari._graph.load_feature_table", return_value=mortality):
            with pytest.raises(ValueError, match="missing=.*03004"):
                ga.build_graph(week="2025/53", backend="networkx")


def test_corrected_identifiers_retain_csv_values():
    week = "2025/53"
    graph = ga.build_graph(week=week, backend="networkx")
    for filename in ga.available_feature_tables() + ["mortality_cases.csv"]:
        raw = pd.read_csv(DATA_DIR / filename, index_col=0)
        assert "03008" not in raw.columns and "03009" not in raw.columns
        name = filename.removesuffix(".csv")
        for node in ["03004", "03005"]:
            assert graph.nodes[node][name] == raw.loc[week, node]


def test_adjacency_reorders_and_validates_duplicates(tmp_path):
    path = tmp_path / "adj.csv"
    path.write_text("CVEGEO,03005,03004\n03005,0,2.5\n03004,2.5,0\n")
    assert _load_weighted_edges(path, ["03004", "03005"]) == [("03004", "03005", 2.5)]
    path.write_text("CVEGEO,03004,03005\n03004,0,2.5\n03004,2.5,0\n")
    with pytest.raises(ValueError, match="Adjacency matrix nodes"):
        _load_weighted_edges(path, ["03004", "03005"])
