"""Shared live and evaluation model. Only supplied training nodes can contribute."""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from profiles import matrix, partition, transform


def bucket(count):
    return np.digitize(count, [1, 2, 5, 10])


class Social:
    def __init__(self, d, users):
        self.users = sorted(users)
        self.g = d.graph.subgraph(self.users).copy()
        self.idx = {u: i for i, u in enumerate(self.users)}
        self.width = max(d.artists) + 1
        self.x = matrix(d.plays, self.users, self.width)
        self.pop = np.array((self.x > 0).sum(0)).ravel()
        self.popular = np.argsort(-self.pop, kind="stable")[
            : np.count_nonzero(self.pop)
        ]
        self.x += matrix(
            {
                u: dict.fromkeys(v, 1)
                for u, v in d.favorites.items()
                if not d.plays.get(u)
            },
            self.users,
            self.width,
        )
        self.active = set(np.flatnonzero(self.x.getnnz(1)))
        self.log = transform(self.x)
        self.labels = {}

    def groups(self, kind="joint", seed=42, res=1):
        key = (kind, seed, res)
        if key not in self.labels:
            self.labels[key] = partition(
                self.g, self.users, self.x if kind == "joint" else None, seed, res
            )[0]
        return self.labels[key]

    def links(self, lists):
        fs = []
        hs = []
        for i, f in enumerate(lists):
            seeds = set(f)
            for u in sorted(seeds):
                fs.append((i, self.idx[u], 1.0))
                others = [
                    self.idx[v]
                    for v in self.g[u]
                    if v not in seeds and self.idx[v] in self.active
                ]
                hs.extend((i, v, 1 / len(others)) for v in others)

        def build(entries):
            if not entries:
                return csr_matrix((len(lists), len(self.users)))
            r, c, v = zip(*entries)
            return csr_matrix((v, (r, c)), shape=(len(lists), len(self.users)))

        return build(fs), build(hs)

    def communities(self, f, labels):
        # Average the members' vectors within each seed community.
        group = csr_matrix((np.ones(len(labels)), (np.arange(len(labels)), labels)))
        pool = normalize(group.T, norm="l1") @ self.log
        return normalize((f @ group) @ pool, norm="l1")

    def signals(self, edges, x=None):
        x = self.log if x is None else x
        return tuple(normalize(m @ x, norm="l1") for m in edges)


def blend(d, h, c, alpha, gamma):
    # Missing channels transfer their weight to the available evidence.
    if not np.any(d):
        d = h
    if not np.any(h):
        h = d
    social = (1 - alpha) * d + alpha * h
    if not np.any(c):
        return social
    if not np.any(social):
        return c
    return (1 - gamma) * social + gamma * c


def recommend(model, friends, policy, k=5):
    f, h = model.links([friends])
    d, i = model.signals((f, h))
    a, g = policy[str(bucket(f.getnnz()))]
    c = model.communities(f, model.groups()) if g else d * 0
    d, i, c = [x.toarray()[0] for x in (d, i, c)]
    scores = blend(d, i, c, a, g)
    order = [int(v) for v in np.argsort(-scores, kind="stable")[:k] if scores[v] > 0]
    for v in model.popular:
        if len(order) >= k:
            break
        if v not in order:
            order.append(int(v))
    return order, (d, i, c, scores), (a, g)
