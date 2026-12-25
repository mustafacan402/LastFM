"""Descriptive analysis only. These partitions never enter held-out evaluation."""

from collections import Counter
import random
import numpy as np
import networkx as nx
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from model import load_data
from profiles import matrix, save, partition, transform


def run():
    d = load_data()
    g = d.graph
    users = sorted(g)
    idx = {u: i for i, u in enumerate(users)}
    n = len(users)
    x = matrix(d.plays, users, max(d.artists) + 1)
    b = transform(x, "binary", "none")
    left, right = np.array([(idx[u], idx[v]) for u, v in g.edges]).T

    def gap(y):
        sizes = np.asarray(y.sum(1)).ravel()
        dot = (y @ y.T).tocoo()
        upper = dot.row < dot.col
        i, j, v = dot.row[upper], dot.col[upper], dot.data[upper]
        total = (v / (sizes[i] + sizes[j] - v)).sum()
        f = np.asarray(y[left].multiply(y[right]).sum(1)).ravel()
        edges = (f / (sizes[left] + sizes[right] - f)).sum()
        a = edges / len(left)
        c = (total - edges) / (n * (n - 1) / 2 - len(left))
        return [a, c, a - c]

    obs = gap(b)
    rng = random.Random(631)
    sets = [set(d.plays[u]) for u in users]
    null = []
    # Curveball trades shuffle the symmetric difference, preserving both margins.
    for step in range(109):
        for _ in range(2 * n):
            i, j = rng.sample(range(n), 2)
            common = sets[i] & sets[j]
            candidates = sorted(sets[i] ^ sets[j])
            rng.shuffle(candidates)
            cut = len(sets[i]) - len(common)
            sets[i] = common.union(candidates[:cut])
            sets[j] = common.union(candidates[cut:])
        if step < 10:
            continue
        y = b.copy()
        y.indices[:] = np.fromiter((a for s in sets for a in sorted(s)), dtype=np.int32)
        assert np.array_equal(y.sum(0), b.sum(0))
        null.append(gap(y)[2])
    report = dict(
        observed=obs,
        null=null,
        p=(1 + sum(z >= obs[2] for z in null)) / 100,
        stability={},
        bridges=[],
    )
    for kind, z in [("social", None), ("joint", x)]:
        base, summary = partition(g, users, z)
        report[kind] = summary
        if z is None:
            labels = base
        for res in (0.8, 1, 1.2):
            for seed in (42, 101, 209):
                lab, stats = partition(g, users, z, seed, res)
                report["stability"][f"{kind}_{res}_{seed}"] = dict(
                    stats,
                    ARI=adjusted_rand_score(base, lab),
                    NMI=normalized_mutual_info_score(base, lab),
                )
    # Same-sized random audiences account for unequal community sizes.
    rng = np.random.default_rng(903)
    cache = {}
    counts = np.bincount(labels)

    def entropy(v):
        p = v / v.sum(-1, keepdims=True)
        return -(p * np.log(np.maximum(p, 1e-20))).sum(-1)

    cols = b.tocsc()
    for a, name in d.artists.items():
        members = cols[:, a].indices
        k = len(members)
        if k < 10:
            continue
        if k not in cache:
            sims = entropy(rng.multivariate_hypergeometric(counts, k, size=2000))
            cache[k] = (sims.mean(), sims.std())
        mu, sd = cache[k]
        freq = Counter(labels[members])
        h = entropy(np.array(list(freq.values())))
        report["bridges"].append(
            dict(
                id=a,
                name=name,
                listeners=k,
                groups=len(freq),
                H=h,
                expected=mu,
                z=(h - mu) / max(sd, 1e-9),
            )
        )
    report["bridges"].sort(key=lambda r: -r["z"])
    report["top"] = {
        str(k): [r["id"] for r in report["bridges"] if r["listeners"] >= k][:10]
        for k in (10, 30, 50, 100)
    }
    report["density"] = nx.density(g)
    report["clustering"] = nx.average_clustering(g)
    save("network", report)


if __name__ == "__main__":
    run()
