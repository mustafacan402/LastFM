"""Explicit artist choices -> people. Only train users supply tag assignments."""

import numpy as np
from sklearn.preprocessing import normalize
from model import DATA, load_data
from profiles import matrix, transform, tags, save, best
from artist_study import SEEDS, split


def similarities(d, users, choices, with_tags=True):
    width = max(d.artists) + 1
    p = matrix(d.plays, users, width)
    p += matrix(
        {
            u: dict.fromkeys(d.favorites.get(u, ()), 1)
            for u in users
            if u not in d.plays
        },
        users,
        width,
    )
    x = transform(p, "binary", "none")
    q = matrix(
        {i: dict.fromkeys(v, 1) for i, v in enumerate(choices)},
        range(len(choices)),
        width,
    )

    def cos(a, b):
        return (normalize(a) @ normalize(b).T).toarray()

    shared = (q @ x.T).toarray()
    idf = np.log((1 + len(users)) / (1 + x.getnnz(0))) + 1
    scores = {
        "cosine": cos(q, x),
        "jaccard": shared / np.maximum(1, q.getnnz(1)[:, None] + x.getnnz(1) - shared),
        "idf": cos(q.multiply(idf), x.multiply(idf)),
    }
    if with_tags:
        feature = tags(users, width)
        scores["tags"] = cos(q @ feature, x @ feature)
        scores["hybrid"] = 0.75 * scores["cosine"] + 0.25 * scores["tags"]
    return scores


def suggest(d, uid, k, method):
    pool = sorted(
        u
        for u in d.graph
        if u != uid and u not in d.graph[uid] and (d.plays.get(u) or d.favorites.get(u))
    )
    if not pool:
        return [], "empty"
    scores = similarities(
        d, pool, [d.favorites[uid]], (DATA / "user_taggedartists.dat").exists()
    )
    if method not in scores or not scores[method].any():
        method = "idf"
    vals = scores[method][0]
    return [
        (pool[i], vals[i]) for i in np.argsort(-vals, kind="stable")[:k] if vals[i] > 0
    ], method


def study():
    d = load_data()
    reports = []
    for j, seed in enumerate(SEEDS):
        train, val, test = split(d.plays, j)
        train = sorted(train)
        graph = d.graph.subgraph(train)
        rng = np.random.default_rng(seed)
        output = {}
        for size in (2, 5):
            results = {}
            for group, ids in [("validation", val), ("test", test)]:
                people = [u for u in ids if len(d.plays[u]) >= size]
                truth = np.array([[v in d.graph[u] for v in train] for u in people])
                # Repeated draws approximate sparse onboarding choices, not declared favorites.
                choices = [
                    rng.choice(sorted(d.plays[u]), size, replace=False)
                    for _ in range(3)
                    for u in people
                ]
                scores = similarities(d, train, choices)
                scores["degree"] = np.tile(
                    [graph.degree(v) for v in train], (len(choices), 1)
                )
                results[group] = {}
                for name, s in scores.items():
                    idx = best(s)
                    matches = np.take_along_axis(np.tile(truth, (3, 1)), idx, 1)
                    matches &= np.take_along_axis(s, idx, 1) > 0
                    count = np.tile(truth.sum(1), 3)
                    disc = 1 / np.log2(np.arange(2, 7))
                    results[group][name] = [
                        matches.mean(),
                        (matches.sum(1) / np.maximum(1, count)).mean(),
                        np.mean(
                            matches
                            @ disc
                            / np.where(
                                count, np.cumsum(disc)[np.minimum(count, 5) - 1], 1
                            )
                        ),
                        matches.any(1).mean(),
                    ]
            chosen = max(
                (k for k in scores if k != "degree"),
                key=lambda k: results["validation"][k][2],
            )
            output[str(size)] = dict(
                results,
                selected=chosen,
                n=len(people),
                no_friend=int(sum(~truth.any(1))),
            )
        reports.append(output)
    save("preferences", reports)


if __name__ == "__main__":
    study()
