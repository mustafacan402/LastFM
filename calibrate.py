"""Produce deployable weights from a separate development split, never from test scores."""

import json
import numpy as np
from profiles import save
from social import Social
from model import ROOT, load_data
from artist_study import tune, scores
from profiles import transform
from social import bucket


def choose(m, t, edges):
    group = bucket(edges[0].getnnz(1))
    results = {}
    for norm in ["l2", "max", "none", "l1"]:
        m.log = transform(m.x, "log", norm)
        pair, p = tune(m, t, edges)
        valid = scores(m, t, edges, m.groups(), list(p.values()))
        results[norm] = (valid[np.arange(len(t)), group, 2].mean(), pair, p)
    norm = max(results, key=lambda k: results[k][0])
    m.log = transform(m.x, "log", norm)
    return (
        norm,
        results[norm][1],
        results[norm][2],
        {k: v[0] for k, v in results.items()},
    )


def run():
    d = load_data()
    ids = np.random.default_rng(6007).permutation(sorted(d.plays)).tolist()
    val = ids[: len(ids) // 5]
    m = Social(d, ids[len(val) :])
    f = m.links([sorted(set(d.graph[u]) & m.idx.keys()) for u in val])
    norm, global_pair, policy, valid = choose(m, [d.plays[u] for u in val], f)
    pref = json.loads((ROOT / "results/preferences.json").read_text(encoding="utf8"))
    options = {}
    for size in ["2", "5"]:
        # Degree is a diagnostic, not a personalized ranking.
        scores = {
            k: np.mean([r[size]["validation"][k][2] for r in pref])
            for k in pref[0][size]["validation"]
            if k != "degree"
        }
        options[size] = max(scores, key=scores.get)
    save(
        "policy",
        dict(
            norm=norm,
            validation=valid,
            artist=policy,
            global_pair=global_pair,
            friends=options,
        ),
    )


if __name__ == "__main__":
    run()
