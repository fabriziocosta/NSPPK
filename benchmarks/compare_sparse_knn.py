"""Compare sparse exact and approximate KNN retrieval with identical metrics."""

import argparse
import json
from time import perf_counter

import numpy as np
from scipy.sparse import random, load_npz
from sklearn.neighbors import KNeighborsClassifier

from nsppk_ann import _ApproxKNeighborsClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", help="Optional CSR .npz of precomputed NSPPK features")
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--metric", choices=["cosine", "euclidean"], default="cosine")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--index-neighbors", type=int, default=30)
    parser.add_argument("--epsilon", type=float, default=0.1)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    X = (load_npz(args.features).tocsr() if args.features else
         random(args.rows, 4096, density=.005, format="csr", dtype=np.float32, random_state=rng))
    if not 0 < args.queries < X.shape[0] or not 0 < args.k <= X.shape[0] - args.queries:
        parser.error("Need positive k and query count, with at least k training rows.")
    X = X[rng.permutation(X.shape[0])].astype(np.float32)
    train, queries = X[args.queries:], X[:args.queries]
    y = np.zeros(train.shape[0], dtype=int)  # Only neighbour retrieval is measured.
    results = {}
    indices = {}
    params = dict(n_neighbors=args.k, metric=args.metric, n_jobs=args.jobs)
    for name, model in (
        ("exact", KNeighborsClassifier(**params)),
        ("approximate", _ApproxKNeighborsClassifier(
            **params, index_neighbors=args.index_neighbors, epsilon=args.epsilon,
        )),
    ):
        start = perf_counter()
        model.fit(train, y)
        fit_s = perf_counter() - start
        model.kneighbors(queries[:1], return_distance=False)  # Warm up query kernels.
        start = perf_counter()
        indices[name] = model.kneighbors(queries, return_distance=False)
        results[name] = dict(fit_seconds=fit_s, query_seconds=perf_counter() - start)
        if name == "approximate":
            results[name]["index_used"] = model.index_ is not None

    results["mean_neighbor_recall_at_k"] = float(np.mean([
        len(set(exact).intersection(approx)) / args.k
        for exact, approx in zip(indices["exact"], indices["approximate"])
    ]))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
