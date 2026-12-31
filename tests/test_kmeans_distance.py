"""K-means by other distances. Prism does not compute K-means under script control, so the partitions are
checked against every partition of small data, and the centres against a general minimizer."""

import itertools

import numpy as np
import pytest
from scipy import optimize
from scipy.spatial import distance

from refract.stats import clustering as CL

Z = np.array([[0.0, 0.2], [0.3, -0.1], [0.1, 0.4], [4.0, 4.2], [4.4, 3.9], [3.8, 9.0], [0.2, 5.0], [4.1, 4.0]])


def _best(cost, n, k):
    """The least total cost over all partitions into k groups; cost(rows) of a group."""
    least = np.inf
    for lab in itertools.product(range(k), repeat=n - 1):
        lab = np.array((0, *lab))
        if len(set(lab.tolist())) == k:
            least = min(least, sum(cost(np.flatnonzero(lab == j)) for j in range(k)))
    return least


@pytest.mark.parametrize("k", [2, 3])
def test_manhattan_finds_the_best_medians(k):
    def cost(r):
        return float(np.abs(Z[r] - np.median(Z[r], axis=0)).sum())
    lab, _ = CL.kmeans_by(Z, k, 1, "MANHATTAN")
    assert sum(cost(np.flatnonzero(lab == j)) for j in range(k)) == pytest.approx(_best(cost, len(Z), k))


def test_cosine_groups_rows_by_direction():
    u = np.array([[1, 0.1], [2, 0.1], [9, 1.0], [0.1, 1], [0.1, 5], [1, 9.0], [1, 1], [3, 3.2]], float)
    u /= np.linalg.norm(u, axis=1, keepdims=True)

    def cost(r):
        return float(len(r) - np.linalg.norm(u[r].sum(0)))  # the sum of 1 - cos to the best direction
    lab, _ = CL.kmeans_by(u, 3, 1, "COSINE")
    assert sum(cost(np.flatnonzero(lab == j)) for j in range(3)) == pytest.approx(_best(cost, len(u), 3))


@pytest.mark.parametrize("power", [1.5, 3.0, 4.0])
def test_minkowski_centres_minimize_the_sum(power):
    c = CL._centre(Z, "MINKOWSKI", power)
    for v in range(2):
        res = optimize.minimize_scalar(lambda q, v=v: (np.abs(Z[:, v] - q) ** power).sum(), bounds=(-1, 10), method="bounded",
                                       options={"xatol": 1e-10})
        assert c[v] == pytest.approx(res.x, abs=1e-6)


def _params(kind, power=2.0, transform="NONE"):
    return {"data": {"variables": [{"col": {"idx": i}} for i in range(2)]}, "calc": {
        "transform": transform, "distance": {"type": kind, "value": power}, "clusterCount": {"min": 1, "max": 3},
        "randomSeed": {"value": 1}}}


@pytest.mark.parametrize("kind, metric", [("MANHATTAN", "cityblock"), ("MINKOWSKI", "minkowski"), ("COSINE", "cosine")])
def test_results_use_the_chosen_distance(kind, metric):
    z = Z + 1
    out = CL.k_means(_params(kind, 3.0), [z[:, 0].tolist(), z[:, 1].tolist()], ["a", "b"])
    m = out["models"]["2"]
    lab = np.zeros(len(z), int)
    for j, c in enumerate(m["clusters"]):
        lab[[p["id"] for p in c["points"]]] = j
    d = distance.squareform(distance.pdist(z, metric, **({"p": 3.0} if metric == "minkowski" else {})))
    s = []
    for i in range(len(z)):
        own = (lab == lab[i]) & (np.arange(len(z)) != i)
        a, b = d[i, own].mean(), d[i, lab != lab[i]].mean()
        s.append((b - a) / max(a, b))
    assert m["silhouetteScore"] == pytest.approx(np.mean(s))


def test_minkowski_of_power_two_is_the_euclidean_distance():
    cols = [Z[:, 0].tolist(), Z[:, 1].tolist()]
    assert CL.k_means(_params("MINKOWSKI", 2.0), cols, ["a", "b"]) == CL.k_means(_params("EUCLIDIAN"), cols, ["a", "b"])


def test_rows_without_a_direction_are_refused():
    cols = [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 3.0, 9.0]]
    with pytest.raises(ValueError, match="row of zeros"):
        CL.k_means(_params("COSINE"), cols, ["a", "b"])
    with pytest.raises(ValueError, match="all equal"):
        CL.k_means(_params("PEARSON"), cols, ["a", "b"])
    with pytest.raises(NotImplementedError):
        CL.k_means(_params("CHEBYSHEV"), cols, ["a", "b"])
