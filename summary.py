"""Fold means, sample SD and paired user bootstrap intervals."""

import json
import numpy as np
from model import ROOT
from profiles import save
from artist_study import SEEDS


def read(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf8"))


def aggregate(values):
    if isinstance(values[0], dict):
        return {k: aggregate([v[k] for v in values]) for k in values[0]}
    x = np.asarray(values)
    return {"mean": x.mean(0).tolist(), "sd": x.std(0, ddof=1).tolist()}


def interval(delta):
    z = np.asarray(delta)
    rng = np.random.default_rng(426)
    means = np.stack(
        [z[rng.integers(len(z), size=len(z))].mean(0) for _ in range(2000)]
    )
    return [z.mean(0).tolist(), *np.quantile(means, [0.025, 0.975], axis=0).tolist()]


def run():
    r = {}
    artists = [read(f"artist_{seed}") for seed in SEEDS]
    ids = [u for row in artists for u in row["users"]]
    assert len(set(ids)) == len(ids) == 1892
    for name in ["budgets", "dense", "controls", "methods", "stability", "tuned"]:
        rows = [a[name].copy() for a in artists]
        for row in rows:
            if name == "controls":
                row["random"] = np.mean([row.pop(f"shuffle{i}") for i in range(25)], 0)
            if name == "tuned":
                for k in row:
                    row[k] = row[k][-1]
        r[name] = aggregate(rows)
    r["intervals"] = {
        k: interval(np.concatenate([a["delta"][k] for a in artists]))
        for k in artists[0]["delta"]
    }
    r["links"] = aggregate([read(f"links_{s}") for s in SEEDS])
    pref = read("preferences")
    r["preferences"] = {}
    for n in ["2", "5"]:
        r["preferences"][n] = aggregate(
            [dict(p[n]["test"], selected=p[n]["test"][p[n]["selected"]]) for p in pref]
        )
    save("summary", r)


if __name__ == "__main__":
    run()
