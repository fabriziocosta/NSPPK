import unittest
import builtins
from unittest.mock import patch

import networkx as nx
import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

import nsppk
from nsppk import _CumlClassifierAdapter
from nsppk import (
    EdgeNSPPKClassifier,
    EdgeNSPPKRegressor,
    NSPPKClassifier,
    NSPPKRegressor,
    NodeNSPPKClassifier,
    NodeNSPPKRegressor,
)


def _graphs():
    graphs = [nx.path_graph(4), nx.cycle_graph(4), nx.path_graph(5), nx.cycle_graph(5)]
    for graph in graphs:
        nx.set_node_attributes(graph, "node", "label")
        nx.set_edge_attributes(graph, "edge", "label")
    return graphs


def _has_cuml_cuda():
    try:
        import cupy
        import cuml  # noqa: F401

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


class CudaRandomForestTests(unittest.TestCase):
    def test_missing_cuml_has_cuda12_and_cuda13_install_guidance(self):
        original_import = builtins.__import__

        def import_without_cuml(name, *args, **kwargs):
            if name == "cuml.ensemble":
                raise ImportError("simulated missing cuML")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_cuml):
            with self.assertRaisesRegex(ImportError, "cuml-cu12.*cuml-cu13"):
                nsppk._load_cuml_random_forest("classifier")

    def test_cuda_shortcut_selects_classifier_or_regressor_for_all_wrappers(self):
        wrappers = (
            (NSPPKClassifier, "classifier"),
            (NodeNSPPKClassifier, "classifier"),
            (EdgeNSPPKClassifier, "classifier"),
            (NSPPKRegressor, "regressor"),
            (NodeNSPPKRegressor, "regressor"),
            (EdgeNSPPKRegressor, "regressor"),
        )
        for wrapper, task in wrappers:
            with self.subTest(wrapper=wrapper.__name__), patch.object(
                nsppk,
                "_load_cuml_random_forest",
                side_effect=lambda selected_task: (
                    RandomForestClassifier() if selected_task == "classifier"
                    else RandomForestRegressor()
                ),
            ) as load_forest:
                model = wrapper(estimator="rf_cuda")
                estimator = model._make_estimator()
                self.assertIsInstance(
                    estimator,
                    RandomForestClassifier if task == "classifier" else RandomForestRegressor,
                )
                load_forest.assert_called_once_with(task)

    def test_cuda_forest_converts_sparse_and_integer_features(self):
        model = NSPPKClassifier(estimator="rf_cuda")
        features = sparse.csr_matrix(np.asarray([[0, 2], [3, 0]], dtype=np.int64))

        converted = model._prepare_estimator_features(features)

        self.assertIsInstance(converted, np.ndarray)
        self.assertEqual(converted.dtype, np.float32)
        self.assertTrue(converted.flags.c_contiguous)
        np.testing.assert_array_equal(converted, [[0, 2], [3, 0]])

    def test_cpu_forest_keeps_sparse_features_unchanged(self):
        model = NSPPKClassifier(estimator="rf")
        features = sparse.csr_matrix([[0, 1], [1, 0]])

        self.assertIs(model._prepare_estimator_features(features), features)

    def test_all_cuda_wrappers_fit_and_predict_with_dense_features(self):
        graphs = _graphs()
        node_count = sum(graph.number_of_nodes() for graph in graphs)
        edge_count = sum(graph.number_of_edges() for graph in graphs)
        cases = (
            (NSPPKClassifier, np.asarray([0, 1, 0, 1]), RandomForestClassifier),
            (NSPPKRegressor, np.linspace(0.0, 1.0, len(graphs)), RandomForestRegressor),
            (NodeNSPPKClassifier, np.arange(node_count) % 2, RandomForestClassifier),
            (NodeNSPPKRegressor, np.linspace(0.0, 1.0, node_count), RandomForestRegressor),
            (EdgeNSPPKClassifier, np.arange(edge_count) % 2, RandomForestClassifier),
            (EdgeNSPPKRegressor, np.linspace(0.0, 1.0, edge_count), RandomForestRegressor),
        )
        for wrapper, targets, forest_type in cases:
            with self.subTest(wrapper=wrapper.__name__), patch.object(
                nsppk,
                "_load_cuml_random_forest",
                side_effect=lambda task: (
                    _CumlClassifierAdapter(
                        RandomForestClassifier(n_estimators=3, random_state=0)
                    )
                    if task == "classifier"
                    else RandomForestRegressor(n_estimators=3, random_state=0)
                ),
            ):
                model = wrapper(estimator="rf_cuda", nbits=4, parallel=False)
                model.fit(graphs, targets)
                predictions = model.predict(graphs)
                expected_type = _CumlClassifierAdapter if forest_type is RandomForestClassifier else forest_type
                self.assertIsInstance(model.estimator_, expected_type)
                self.assertEqual(np.asarray(predictions).shape[0], len(targets))
                if wrapper in (NSPPKClassifier, NodeNSPPKClassifier, EdgeNSPPKClassifier):
                    self.assertEqual(model.predict_proba(graphs).shape[0], len(targets))

    def test_cuda_classifier_preserves_string_labels(self):
        with patch.object(
            nsppk,
            "_load_cuml_random_forest",
            return_value=_CumlClassifierAdapter(
                RandomForestClassifier(n_estimators=3, random_state=0)
            ),
        ):
            model = NSPPKClassifier(estimator="rf_cuda", nbits=4, parallel=False)
            graphs = _graphs()
            labels = np.asarray(["inactive", "active", "inactive", "active"])
            model.fit(graphs, labels)

            self.assertEqual(model.classes_.tolist(), ["active", "inactive"])
            self.assertEqual(set(model.predict(graphs)), set(labels))
            self.assertEqual(model.predict_proba(graphs).shape, (len(labels), 2))

    def test_cuda_forest_tuning_supports_graph_and_entity_rows(self):
        try:
            from nsppk_tuning import _load_skopt

            _load_skopt()
        except ImportError:
            self.skipTest("scikit-optimize is not installed")

        def fake_cuml_classifier(_task):
            return _CumlClassifierAdapter(
                RandomForestClassifier(n_estimators=3, random_state=0)
            )

        graphs = _graphs()
        with patch.object(nsppk, "_load_cuml_random_forest", side_effect=fake_cuml_classifier):
            graph_model = NSPPKClassifier(
                estimator="rf_cuda", nbits=4, parallel=False
            )
            graph_model.tune(
                graphs,
                np.asarray([0, 1, 0, 1]),
                search_space={"radius": [0, 1]},
                cv=2,
                n_lhs_trials=1,
                n_additional_trials=1,
            )

            node_model = NodeNSPPKClassifier(
                estimator="rf_cuda", nbits=4, parallel=False
            )
            node_model.tune(
                graphs,
                np.arange(sum(graph.number_of_nodes() for graph in graphs)) % 2,
                search_space={"radius": [0, 1]},
                cv=2,
                n_lhs_trials=1,
                n_additional_trials=1,
            )

    @unittest.skipUnless(_has_cuml_cuda(), "requires cuML and an available CUDA GPU")
    def test_cuda_hardware_smoke(self):
        graphs = _graphs()
        model = NSPPKClassifier(estimator="rf_cuda", nbits=4, parallel=False)
        model.fit(graphs, np.asarray([0, 1, 0, 1]))
        self.assertEqual(model.predict(graphs).shape, (len(graphs),))


if __name__ == "__main__":
    unittest.main()
