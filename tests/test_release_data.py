"""Integration checks for the bundled 2003–2025 data release."""

import unittest

import numpy as np
import pandas as pd

import graphari as ga
from graphari._data import DATA_DIR, load_feature_table


class BundledDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = ga.load_feature_tables()
        cls.weeks = ga.available_epiweeks()
        cls.mortality = load_feature_table(DATA_DIR / "mortality_cases.csv")

    def test_default_tables_include_all_2025_weeks(self):
        self.assertEqual(len(self.weeks), 1201)
        self.assertEqual(self.weeks[0], "2003/01")
        self.assertEqual(self.weeks[-1], "2025/53")
        self.assertEqual(
            [week for week in self.weeks if week.startswith("2025/")],
            [f"2025/{week:02d}" for week in range(1, 54)],
        )
        self.assertEqual(len(self.tables), 5)
        for name, table in self.tables.items():
            with self.subTest(feature=name):
                self.assertEqual(list(table.index), self.weeks)
                self.assertEqual(table.shape, (1201, 2478))
                self.assertTrue(table.index.is_unique)
                self.assertTrue(table.columns.is_unique)
                self.assertTrue(np.isfinite(table.to_numpy()).all())

    def test_calendar_and_mortality_cover_the_feature_span(self):
        calendar = pd.read_csv(DATA_DIR / "Epidemiological_Weeks.csv")
        calendar_weeks = (
            calendar["Year"].astype(str)
            + "/"
            + calendar["Week_Number"].astype(str).str.zfill(2)
        )
        self.assertEqual(sorted(calendar_weeks.unique()), self.weeks)
        self.assertEqual(list(self.mortality.index), self.weeks)
        reference = next(iter(self.tables.values()))
        self.assertTrue(self.mortality.columns.equals(reference.columns))

    def test_graph_default_end_includes_week_53_and_csv_values(self):
        graphs = ga.build_graphs(start_week="2025/52", backend="networkx")
        self.assertEqual(list(graphs), ["2025/52", "2025/53"])
        graph = graphs["2025/53"]
        self.assertEqual(graph.graph["epidemiological_week"], "2025/53")
        self.assertEqual(graph.number_of_nodes(), 2478)
        node = "24028"
        for name, table in self.tables.items():
            with self.subTest(feature=name):
                self.assertEqual(graph.nodes[node][name], table.loc["2025/53", node])
        self.assertEqual(
            graph.nodes[node]["mortality_cases"], self.mortality.loc["2025/53", node]
        )
        matrix, order = ga.get_node_feature_matrix(graph)
        self.assertEqual(matrix.shape, (2478, 5))
        self.assertTrue(np.isfinite(matrix).all())
        edge_index = ga.get_edge_index(graph, order)
        self.assertEqual(edge_index.shape, (2, 2 * graph.number_of_edges()))

    def test_municipality_creation_still_uses_the_historical_boundary(self):
        graphs = ga.build_graphs(weeks=["2024/29", "2024/30"], backend="networkx")
        self.assertNotIn("24059", graphs["2024/29"])
        self.assertIn("24059", graphs["2024/30"])


if __name__ == "__main__":
    unittest.main()
