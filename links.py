"""Edge-disjoint link prediction. Refit online for existing users only."""

import random
import numpy as np
import networkx as nx
from gensim.models import Word2Vec
from scipy.sparse import diags
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import normalize
from model import load_data
from profiles import matrix, partition, save, tags, transform, rank_metrics


def node2vec(g, users, seed, q=2):
    # p=1. An outward step has weight 1/q, all other steps have weight 1.
    rng = random.Random(seed)
    walks = []
    for u in users:
        for _ in range(6):
            path = [u]
            while len(path) < 20 and g[path[-1]]:
                neighbors = list(g[path[-1]])
                weights = [
                    1 if len(path) == 1 or v == path[-2] or v in g[path[-2]] else 1 / q
                    for v in neighbors
                ]
                path.append(rng.choices(neighbors, weights)[0])
            walks.append(list(map(str, path)))
    w = Word2Vec(
        walks,
        sg=1,
        vector_size=32,
        min_count=1,
        window=5,
        epochs=5,
        workers=1,
        seed=seed,
        hashfxn=int,
    )
    return normalize(
        np.array([w.wv[str(u)] if g.degree(u) else np.zeros(32) for u in users])
    )


def features(d, g, users, seed):
    x = matrix(d.plays, users, max(d.artists) + 1)
    b = transform(x, "binary", "l2")
    social, _ = partition(g, users, seed=seed)
    adj = nx.to_scipy_sparse_array(g, nodelist=users, dtype=float)
    deg = adj.sum(axis=1)
    common = (adj @ adj.T).toarray()
    aa = (adj @ diags(1 / np.log(np.maximum(deg, 2))) @ adj.T).toarray()
    music = [b, transform(x), normalize(b @ tags(users, x.shape[1]))]
    cos = [(z @ z.T).toarray().astype("f") for z in music]
    embedding = node2vec(g, users, seed)
    return [
        common,
        aa,
        common / np.maximum(deg[:, None] + deg - common, 1),
        np.outer(deg, deg),
        *cos,
        embedding @ embedding.T,
        social[:, None] == social,
    ]


def pairs(a):
    return np.array(np.where(np.triu(a, 1))).T


def split(d, seed):
    users = sorted(d.graph)
    rng = np.random.default_rng(seed)
    adj = nx.to_numpy_array(d.graph, nodelist=users, dtype=bool)
    edges = rng.permutation(pairs(adj))
    train, test = np.split(edges, [int(0.7 * len(edges)), int(0.9 * len(edges))])[1:]
    g = d.graph.copy()
    g.remove_edges_from((users[i], users[j]) for i, j in np.vstack([train, test]))
    return users, adj, train, test, g


def sample(rng, adj, train, test, allowed):
    # Restrict BOTH classes to common-neighbor pairs in the hard task.
    pos = [z[allowed[tuple(z.T)]] for z in (train, test)]
    pool = pairs(~adj & allowed)
    neg = pool[rng.choice(len(pool), sum(map(len, pos)), replace=False)]
    return [
        (np.vstack([x, y]), np.repeat([1, 0], len(x)))
        for x, y in zip(pos, np.split(neg, [len(pos[0])]))
    ]


def design(arr, ids, cols):
    return np.column_stack([arr[k][tuple(ids.T)] for k in cols])


def fit(arr, train, cols, seed):
    x, y = train
    return GradientBoostingClassifier(
        n_estimators=70, max_depth=3, random_state=seed
    ).fit(design(arr, x, cols), y)


def experiment(seed, query=None):
    d = load_data()
    users, adj, train, test, g = split(d, seed)
    rng = np.random.default_rng(seed)
    arr = features(d, g, users, seed)
    report = {}
    allcols = list(range(9))
    for mode, allowed in [("random", np.ones_like(adj)), ("hard", arr[0] > 0)]:
        tr, (te, y) = sample(rng, adj, train, test, allowed)
        models = {
            "cosine": [4],
            "common": [0],
            "structure": [0, 1, 2, 3],
            "music": [4, 5, 6],
            "node2vec": [7],
            "without_embedding": [0, 1, 2, 3, 4, 5, 6, 8],
            "without_tags": [0, 1, 2, 3, 4, 5, 7, 8],
            "combined": allcols[:-1],
            "community": allcols,
        }
        res = {"train_pairs": len(tr[0]), "test_pairs": len(y)}
        for name, cols in models.items():
            if name in ("cosine", "common"):
                score = design(arr, te, cols)[:, 0]
            else:
                model = fit(arr, tr, cols, seed)
                score = model.predict_proba(design(arr, te, cols))[:, 1]
            res[name] = [roc_auc_score(y, score), average_precision_score(y, score)]
        report[mode] = res
        if mode == "random":
            truth = np.zeros_like(adj)
            truth[tuple(test.T)] = True
            truth |= truth.T.copy()
            # Exclude known positives and every training pair, including sampled negatives.
            eligible = ~adj | truth
            np.fill_diagonal(eligible, False)
            eligible[tuple(tr[0].T)] = False
            eligible &= eligible.T.copy()
            candidates = pairs(eligible)
            scores = np.full(adj.shape, -np.inf)
            for chunk in np.array_split(candidates, 32):
                scores[tuple(chunk.T)] = model.predict_proba(design(arr, chunk, cols))[
                    :, 1
                ]
            scores = np.maximum(scores, scores.T)
            mask = truth.any(1)
            order = np.argsort(-scores[mask], axis=1, kind="stable")
            report["ranking"] = dict(
                rank_metrics(order[:, :5], truth[mask]),
                users=mask.sum(),
                mrr=np.mean(
                    1 / (1 + np.take_along_axis(truth[mask], order, axis=1).argmax(1))
                ),
            )
    return report


def suggest(d, uid, k):
    # Learn from masked legacy edges, then score currently unlinked pairs in the live graph.
    base = load_data()
    people, adj, tr, te, g = split(base, 401)
    f = features(base, g, people, 401)
    train, _ = sample(np.random.default_rng(401), adj, tr, te, np.ones_like(adj))
    model = fit(f, train, list(range(9)), 401)
    del f
    users = sorted(d.graph)
    live = features(d, d.graph, users, 401)
    ids = np.array(
        [
            (users.index(uid), j)
            for j, v in enumerate(users)
            if v != uid and v not in d.graph[uid]
        ]
    )
    if not len(ids):
        return []
    prob = model.predict_proba(design(live, ids, range(9)))[:, 1]
    return [
        (users[ids[j, 1]], prob[j], int(live[0][tuple(ids[j])]))
        for j in np.argsort(-prob, kind="stable")[:k]
    ]


if __name__ == "__main__":
    import sys

    for seed in map(int, sys.argv[1:]):
        save(f"links_{seed}", experiment(seed))
