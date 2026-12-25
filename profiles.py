"""Training-only profile matrices. Integer IDs remain distinct across node types."""

import json
import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfTransformer
from model import DATA, ROOT, rows


def save(name, result):
    (ROOT / "results" / f"{name}.json").write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            default=lambda v: v.tolist(),
            allow_nan=False,
        ),
        encoding="utf8",
    )


def matrix(profiles, users, width):
    items = [
        (i, a, w) for i, u in enumerate(users) for a, w in profiles.get(u, {}).items()
    ]
    if not items:
        return csr_matrix((len(users), width))
    i, a, w = zip(*items)
    return csr_matrix((w, (i, a)), shape=(len(users), width), dtype=float)


def transform(x, kind="log", norm="l2"):
    y = x.copy()
    y.data = {"binary": np.ones_like, "log": np.log1p, "sqrt": np.sqrt, "raw": np.copy}[
        kind
    ](y.data)
    return y if norm == "none" else normalize(y, norm=norm)


def tags(users, width):
    # Count assignments by training users only. Unseen artists get no tag vector.
    allowed = set(users)
    pairs = [
        (int(a), int(t))
        for u, a, t in rows(
            DATA / "user_taggedartists.dat", ("userID", "artistID", "tagID")
        )
        if int(u) in allowed
    ]
    if not pairs:
        return csr_matrix((width, 1))
    a, t = zip(*pairs)
    x = csr_matrix((np.ones(len(a)), (a, t)), shape=(width, max(t) + 1))
    nz = x.getnnz(axis=1) > 0
    return TfidfTransformer(sublinear_tf=True).fit(x[nz]).transform(x)


def partition(g, users, x=None, seed=42, resolution=1):
    h = g.copy()
    if x is not None:
        # Negative artist IDs avoid collisions. Equal total edge mass for both layers.
        w = transform(x, "log", "l1").tocoo()
        scale = max(1, g.number_of_edges()) / max(1, w.sum())
        h.add_weighted_edges_from(
            (users[i], -int(a), float(v * scale))
            for i, a, v in zip(w.row, w.col, w.data)
        )
    groups = (
        nx.community.louvain_communities(h, seed=seed, resolution=resolution)
        if h.number_of_edges()
        else [{u} for u in h]
    )
    idx = {u: j for j, c in enumerate(groups) for u in c}
    q = (
        nx.community.modularity(h, groups, resolution=resolution)
        if h.number_of_edges()
        else 0
    )
    return np.array([idx[u] for u in users]), dict(
        nodes=len(h), edges=h.number_of_edges(), groups=len(groups), Q=q
    )


def rank_metrics(order, truth):
    hits = np.take_along_axis(truth, order, axis=1)
    count = truth.sum(1)
    gain = 1 / np.log2(np.arange(2, 7))
    return dict(
        precision=hits.mean(),
        recall=np.mean(hits.sum(1) / np.maximum(count, 1)),
        hit=hits.any(1).mean(),
        ndcg=np.mean(
            (hits @ gain)
            / np.where(count, np.cumsum(gain)[np.minimum(count, 5) - 1], 1)
        ),
        mrr5=(hits / np.arange(1, 6)).max(1).mean(),
    )


def best(scores):
    # Stable ties preserve ascending IDs. Do not return zero-score matches.
    return np.argsort(-scores, axis=1, kind="stable")[:, :5]
