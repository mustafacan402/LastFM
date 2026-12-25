"""Five disjoint outer folds. Select weights on an inner validation subset only."""

import itertools
import sys
import numpy as np
from sklearn.model_selection import KFold
from model import load_data
from profiles import save, transform
from social import Social, bucket

SEEDS = [401, 409, 419, 421, 431]
GAIN = 1 / np.log2(np.arange(2, 7))
GRID = list(
    itertools.product([0, 0.3, 0.6, 0.8, 1], [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1])
)


def split(users, j):
    allids = np.array(sorted(users))
    train, test = list(KFold(5, shuffle=True, random_state=3031).split(allids))[j]
    tr = np.random.default_rng(SEEDS[j]).permutation(allids[train])
    return [
        list(map(int, x))
        for x in (
            tr[len(users) * 15 // 100 :],
            tr[: len(users) * 15 // 100],
            allids[test],
        )
    ]


def evaluate(model, truth, signals, weights):
    # Evaluate exact top five across a grid. Sparse rows avoid dense user x catalog x grid cubes.
    weights = np.asarray(weights)
    out = np.empty((len(truth), len(weights), 3))
    channels = [s.tocsr() for s in signals]
    for y in channels:
        y.sort_indices()
    for i, t in enumerate(truth):
        ids = []
        vals = []
        for s in channels:
            sl = slice(s.indptr[i], s.indptr[i + 1])
            ids.append(s.indices[sl])
            vals.append(s.data[sl])
        keys = np.unique(np.concatenate(ids + [model.popular[:5]]))
        x = np.zeros((len(ids), len(keys)))
        for row, (k, v) in enumerate(zip(ids, vals)):
            x[row, np.searchsorted(keys, k)] = v
        if len(ids) == 3:
            if not len(ids[0]):
                x[0] = x[1]
            if not len(ids[1]):
                x[1] = x[0]
        score = weights @ x
        # Include tied boundary items in stable ID order. Fill vacancies by listener count.
        top = np.argpartition(-score, 4, axis=1)[:, :5]
        chosen = np.take_along_axis(score, top, axis=1)
        threshold = chosen.min(1)
        for r in np.where(
            (threshold <= 0)
            | (
                (score == threshold[:, None]).sum(1)
                > (chosen == threshold[:, None]).sum(1)
            )
        )[0]:
            order = [
                k for k in np.argsort(-score[r], kind="stable")[:5] if score[r, k] > 0
            ]
            order.extend(
                q for q in np.searchsorted(keys, model.popular[:5]) if q not in order
            )
            top[r] = order[:5]
        top.sort(axis=1)
        sort = np.argsort(
            -np.take_along_axis(score, top, axis=1), axis=1, kind="stable"
        )
        top = np.take_along_axis(top, sort, axis=1)
        # If there is no evidence, popularity order matters for NDCG.
        result = keys[top]
        for r in np.flatnonzero(threshold <= 0):
            found = [
                int(k) for k in result[r] if score[r, np.searchsorted(keys, k)] > 0
            ]
            result[r] = (found + [k for k in model.popular[:5] if k not in found])[:5]
        hit = np.isin(result, list(t))
        out[i, :, 0] = hit.mean(1)
        out[i, :, 1] = hit.sum(1) / len(t)
        out[i, :, 2] = (hit @ GAIN) / GAIN[: len(t)].sum()
    return out


def scores(m, t, edges, lab, grid):
    f, h = edges
    d, i = m.signals(edges)
    c = m.communities(f, lab)
    return evaluate(
        m, t, [d, i, c], [[(1 - a) * (1 - g), a * (1 - g), g] for a, g in grid]
    )


def tune(m, t, edges):
    arr = scores(m, t, edges, m.groups(), GRID)
    single = GRID[arr[:, :, 2].mean(0).argmax()]
    groups = bucket(edges[0].getnnz(1))
    policy = {"0": (0, 0)}
    for b in range(1, 5):
        valid = arr[groups == b, :, 2]
        policy[str(b)] = GRID[valid.mean(0).argmax()] if len(valid) else single
    return single, policy


def gridsearch(m, t, edges, norm, center=None):
    # Mix per-user vectors before normalizing each channel. Row sums depend on beta for L2.
    base = transform(m.x, "binary", norm)
    log = transform(m.x, "log", norm)
    if center is None:
        bs, aa = range(0, 101, 10), range(0, 101, 5)
    else:
        b, a = center
        bs = range(max(0, b - 10), min(100, b + 10) + 1, 2)
        aa = range(max(0, a - 5), min(100, a + 5) + 1)
    best = (-1, None)
    for b in bs:
        d, h = m.signals(edges, (1 - b / 100) * base + b / 100 * log)
        z = evaluate(m, t, [d, h, d * 0], [[1 - a / 100, a / 100, 0] for a in aa])[
            :, :, 2
        ].mean(0)
        if z.max() > best[0]:
            best = (z.max(), (b, aa[z.argmax()]))
    return best[1]


def study(j):
    data = load_data()
    train, val, test = split(data.plays, j)
    m = Social(data, train)
    rng = np.random.default_rng(SEEDS[j])

    def info(ids):
        return [data.plays[u] for u in ids], [
            list(map(int, rng.permutation(sorted(set(data.graph[u]) & set(train)))))
            for u in ids
        ]

    vt, vf = info(val)
    tt, tf = info(test)
    single, policy = tune(m, vt, m.links(vf))
    r = dict(
        single=single,
        policy=policy,
        users=test,
        methods={},
        budgets={},
        controls={},
        stability={},
        dense={},
        tuned={},
        weights={},
        delta={},
    )
    lab = m.groups()

    def bench(t, edges, x, a=0.6):
        d, h = m.signals(edges, x)
        return evaluate(m, t, [d, h, d * 0], [[1 - a, a, 0]])[:, 0]

    v3 = m.links([f[:3] for f in vf])
    t3 = m.links([f[:3] for f in tf])
    for kind, norm in itertools.product(
        ["binary", "raw", "sqrt", "log"], ["l1", "l2", "max", "none"]
    ):
        r["methods"][kind + "_" + norm] = bench(
            tt, t3, transform(m.x, kind, norm)
        ).mean(0)
    for norm in ["l1", "l2"]:
        base = transform(m.x, "binary", norm)
        log = transform(m.x, "log", norm)
        for b in [0, 0.25, 0.5, 0.75, 1]:
            r["methods"][f"{norm}_beta{b}"] = bench(
                tt, t3, (1 - b) * base + b * log
            ).mean(0)
        coarse = gridsearch(m, vt, v3, norm)
        b, a = gridsearch(m, vt, v3, norm, coarse)
        r["tuned"][norm] = [
            b / 100,
            a / 100,
            bench(tt, t3, (1 - b / 100) * base + b / 100 * log, a / 100).mean(0),
        ]
    full = m.links(tf)
    grid = [(0, 0), (0.6, 0), single] + list(policy.values())
    raw = scores(m, tt, full, lab, grid)
    labels = bucket(full[0].getnnz(1))
    adaptive = raw[np.arange(len(tt)), 3 + labels]
    for name, y in [
        ("direct", raw[:, 0]),
        ("fixed", raw[:, 1]),
        ("global", raw[:, 2]),
        ("adaptive", adaptive),
    ]:
        r["methods"][name] = y.mean(0)
    r["delta"]["adaptive"] = (adaptive - raw[:, 1]).tolist()
    votes = full[0] @ transform(m.x, "binary", "none")
    for name, x in [("votes", votes), ("popular", votes * 0)]:
        r["methods"][name] = evaluate(m, tt, [x], [[1]])[:, 0].mean(0)
    mask = np.array([len(f) >= 10 for f in tf])
    r["dense_n"] = mask.sum()
    one = m.links([f[:1] for f in tf])
    for kind in ["joint", "social"]:
        for res in [0.8, 1, 1.2]:
            for seed in [42, 101, 209]:
                r["stability"][f"{kind}_{res}_{seed}"] = scores(
                    m, tt, one, m.groups(kind, seed, res), [(0.6, 0.5)]
                )[:, 0].mean(0)
    for name, groups in [("global", np.zeros_like(lab)), ("joint", lab)] + [
        ("shuffle" + str(k), rng.permutation(lab)) for k in range(25)
    ]:
        r["controls"][name] = scores(m, tt, one, groups, [(0.6, 0.5)])[:, 0].mean(0)
    for cap in [1, 3, 5, 10, "all", "high", "low"]:

        def choose(f):
            if cap == "all":
                return f
            if cap in ("high", "low"):
                return sorted(
                    f, key=lambda u: ((-1 if cap == "high" else 1) * m.g.degree(u), u)
                )[:3]
            return f[:cap]

        gammas = [(0.6, g) for g in [0, 0.05, 0.1, 0.2, 0.35, 0.50, 0.75, 1]]
        pick = (
            scores(m, vt, m.links(list(map(choose, vf))), lab, gammas)[:, :, 2]
            .mean(0)
            .argmax()
        )
        r["weights"][str(cap)] = gammas[pick][1]
        values = []
        for repeat in range(10 if isinstance(cap, int) else 1):
            f = tf if repeat == 0 else [rng.permutation(z).tolist() for z in tf]
            edges = m.links(list(map(choose, f)))
            s = scores(
                m,
                tt,
                edges,
                lab,
                [(0, 0), (0.6, 0), (0.6, 0.2), (0.6, 0.5), gammas[pick]],
            )
            social = scores(m, tt, edges, m.groups("social"), [(0.6, 0.2)])
            values.append(np.concatenate([s, social], axis=1))
        y = np.mean(values, axis=0)
        r["budgets"][str(cap)] = y.mean(0)
        r["dense"][str(cap)] = y[mask].mean(0)
        r["delta"][str(cap)] = (y[:, 4] - y[:, 1]).tolist()
    save(f"artist_{SEEDS[j]}", r)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(study, list(map(int, sys.argv[1:])) or range(5)))
