import unittest

import networkx as nx
import numpy as np
from scipy.sparse import issparse
from sklearn.base import clone

from nsppk import NSPPKClassifier

try:
    import pynndescent
except ImportError:
    pynndescent = None


def _graphs(n):
    graphs = []
    for i in range(n):
        g = nx.path_graph(4 + i % 5)
        nx.set_node_attributes(g, "odd" if i % 2 else "even", "label")
        graphs.append(g)
    return graphs


@unittest.skipIf(pynndescent is None, "requires the optional ann extra")
class ApproximateKNNTests(unittest.TestCase):
    def test_graph_classifier_keeps_features_sparse(self):
        graphs = _graphs(60)
        y = np.array(["even", "odd"] * 30)
        for k, metric in (("auto", "cosine"), (3, "euclidean")):
            with self.subTest(k=k, metric=metric):
                params = {"metric": metric, "weights": "distance", "n_jobs": 1}
                kwargs = dict(k=k, parallel=False, nbits=10)
                ann = NSPPKClassifier(
                    estimator="ann", estimator_params={**params, "index_neighbors": 10},
                    **kwargs,
                )
                ann = clone(ann).fit(graphs[:50], y[:50])
                self.assertIsNotNone(ann.estimator_.index_)
                self.assertTrue(issparse(ann.estimator_.index_._raw_data))
                self.assertTrue(issparse(ann.estimator_.exact_._fit_X))
                self.assertTrue(1 <= ann.selected_k_ <= 30)
                self.assertEqual(ann.k_validation_scores_ is not None, k == "auto")
                exact = NSPPKClassifier(
                    estimator="knn", k=ann.selected_k_, parallel=False, nbits=10,
                    estimator_params=params,
                ).fit(graphs[:50], y[:50])
                predicted = ann.predict(graphs[50:])
                np.testing.assert_array_equal(predicted, exact.predict(graphs[50:]))
                np.testing.assert_array_equal(predicted, y[50:])
                np.testing.assert_allclose(ann.predict_proba(graphs[50:]).sum(axis=1), 1)

    def test_tiny_training_set_uses_sparse_exact_fallback(self):
        graphs = _graphs(2)
        model = NSPPKClassifier(estimator="ann", k=1, parallel=False).fit(graphs, [0, 1])
        self.assertIsNone(model.estimator_.index_)
        self.assertTrue(issparse(model.estimator_.exact_._fit_X))
        np.testing.assert_array_equal(model.predict(graphs), [0, 1])
