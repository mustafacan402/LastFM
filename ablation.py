"""Paired sensitivity checks for the adaptive model on the same outer users."""

import numpy as np
from profiles import save, transform
from artist_study import split, SEEDS, scores, tune
from model import load_data
from social import Social, bucket
from summary import aggregate, interval, read


def compare(j):
    data = load_data()
    train, val, test = split(data.plays, j)
    m = Social(data, train)

    def batch(ids):
        return [data.plays[u] for u in ids], m.links(
            [sorted(set(data.graph[u]) & m.idx.keys()) for u in ids]
        )

    vt, ve = batch(val)
    tt, te = batch(test)
    groups = bucket(te[0].getnnz(1))
    lab = m.groups()

    def apply(policy):
        y = scores(m, tt, te, lab, list(policy.values()))
        return y[np.arange(len(test)), groups]

    _, p = tune(m, vt, ve)
    base = apply(p)
    assert np.allclose(
        base.mean(0), read("artist_" + str(SEEDS[j]))["methods"]["adaptive"]
    )
    rows = {
        "adaptive": base,
        "zero_gamma": apply({k: (a, 0) for k, (a, g) in p.items()}),
    }
    for norm in ["max", "none", "l1"]:
        m.log = transform(m.x, "log", norm)
        rows[norm] = apply(tune(m, vt, ve)[1])
    from calibrate import choose

    norm, _, policy, _ = choose(m, vt, ve)
    rows["selected"] = apply(policy)
    rows["selected_off"] = apply({k: (a, 0) for k, (a, g) in policy.items()})
    return rows, norm


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=3) as pool:
        folds, norms = zip(*pool.map(compare, range(5)))
    save(
        "ablation",
        dict(
            norms=norms,
            community_delta=interval(
                np.concatenate([r["selected"] - r["selected_off"] for r in folds])
            ),
            fixed_delta=interval(
                np.concatenate(
                    [
                        r["selected"]
                        - r["adaptive"]
                        + read("artist_" + str(seed))["delta"]["adaptive"]
                        for seed, r in zip(SEEDS, folds)
                    ]
                )
            ),
            metrics=aggregate([{k: v.mean(0) for k, v in r.items()} for r in folds]),
            paired={
                k: interval(np.concatenate([r["adaptive"] - r[k] for r in folds]))
                for k in folds[0]
                if k != "adaptive"
            },
        ),
    )
