"""Optional indexed nearest-neighbour classification for NSPPK."""

from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix, issparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, column_or_1d


class _ApproxKNeighborsClassifier(ClassifierMixin, BaseEstimator):
    """Build a PyNNDescent index without densifying CSR feature matrices."""

    def __init__(self, n_neighbors=30, *, metric="euclidean", weights="uniform",
                 index_neighbors=30, epsilon=0.1, n_jobs=-1, random_state=0):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.index_neighbors = index_neighbors
        self.epsilon = epsilon
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        try:
            from pynndescent import NNDescent
        except ImportError as exc:
            raise ImportError(
                "estimator='ann' requires PyNNDescent. Install it with pip install 'nsppk[ann]'."
            ) from exc

        if self.metric not in ("euclidean", "cosine"):
            raise ValueError("ANN metric must be 'euclidean' or 'cosine'.")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("ANN weights must be 'uniform' or 'distance'.")
        if (not isinstance(self.index_neighbors, Integral)
                or isinstance(self.index_neighbors, (bool, np.bool_))
                or self.index_neighbors < 2):
            raise ValueError("index_neighbors must be an integer of at least 2.")
        X = check_array(X, accept_sparse="csr", dtype=np.float32)
        y = column_or_1d(y)
        if X.shape[0] != len(y):
            raise ValueError("X and y must contain the same number of rows.")
        check_classification_targets(y)
        classes, codes = np.unique(y, return_inverse=True)

        index = None
        exact = NearestNeighbors(metric=self.metric, algorithm="brute", n_jobs=self.n_jobs)
        exact.fit(X)
        # Tiny datasets and all-neighbour queries need no approximate index.
        if X.shape[0] > max(self.n_neighbors, self.index_neighbors) + 1:
            if issparse(X):
                X = csr_matrix(X, copy=True)
                X.sum_duplicates()
                X.sort_indices()
            index = NNDescent(
                X, metric=self.metric, n_neighbors=self.index_neighbors,
                n_jobs=self.n_jobs, random_state=self.random_state,
            )
            index.prepare()
        self.index_ = index
        self.exact_ = exact
        self.classes_, self._codes = classes, codes
        self.n_features_in_ = X.shape[1]
        self._sparse = issparse(X)
        return self

    def kneighbors(self, X, n_neighbors=None, return_distance=True):
        check_is_fitted(self, "index_")
        X = check_array(X, accept_sparse="csr", dtype=np.float32)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}.")
        k = self.n_neighbors if n_neighbors is None else n_neighbors
        if not isinstance(k, Integral) or not 1 <= k <= len(self._codes):
            raise ValueError("n_neighbors must be between 1 and the training set size.")
        if self.index_ is None or k >= len(self._codes):
            return self.exact_.kneighbors(X, k, return_distance=return_distance)
        if issparse(X):
            X = csr_matrix(X, copy=True)
            X.sum_duplicates()
            X.sort_indices()
        if issparse(X) != self._sparse:
            raise ValueError("Fit and query features must both be sparse or both dense.")
        indices, distances = self.index_.query(X, k=k, epsilon=self.epsilon)
        # A disconnected index can return placeholders, even as finite
        # distances with duplicated IDs in some PyNNDescent versions.
        ordered_ids = np.sort(indices, axis=1)
        invalid = (
            np.any((indices < 0) | (indices >= len(self._codes)) |
                   ~np.isfinite(distances) | (distances < 0), axis=1)
            | np.any(ordered_ids[:, 1:] == ordered_ids[:, :-1], axis=1)
            | np.any(distances[:, 1:] < distances[:, :-1], axis=1)
        )
        if np.any(invalid):
            distances[invalid], indices[invalid] = self.exact_.kneighbors(X[invalid], k)
        return (distances, indices) if return_distance else indices

    def predict_proba(self, X):
        distances, indices = self.kneighbors(X)
        if self.weights == "distance":
            zero = distances == 0
            weights = np.divide(1.0, distances, out=np.zeros_like(distances, dtype=float),
                                where=~zero)
            weights[zero.any(axis=1)] = zero[zero.any(axis=1)]
        else:
            weights = np.ones_like(distances, dtype=float)
        votes = np.zeros((len(indices), len(self.classes_)))
        np.add.at(votes, (np.arange(len(indices))[:, None], self._codes[indices]), weights)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
