"""Kullanıcı bazlı soğuk başlangıç deneyi. Sonuçlar results/evaluation.json'a yazılır."""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from model import ROOT, Recommender, load_data

GRID = (0.0, 0.15, 0.35, 0.6, 0.85)
METRICS = ("precision", "recall", "ndcg")


def metrics(ranking, truth, k):
    hits = [int(a in truth) for a in ranking[:k]]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(truth))))
    gain = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    return (sum(hits) / k, sum(hits) / len(truth), gain / ideal)


def observe(data, model, targets, seed, limit):
    for u in targets:
        known = sorted(v for v in data.graph[u] if v in model.graph)
        random.Random(seed * 100003 + u).shuffle(known)
        friends = known if limit is None else known[:limit]
        yield u, friends, model.signals(friends)


def averages(values):
    return dict(zip(METRICS, map(fmean, zip(*values))))


def paired_interval(deltas, seed):
    rng = random.Random(seed)
    samples = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(2000))
    return {"mean": fmean(deltas), "low": samples[49], "high": samples[1949]}


def test_scenario(data, model, targets, seed, limit, k, weight):
    scores = defaultdict(list)
    catalog = defaultdict(set)
    friend_counts = []
    reachable = []
    for u, friends, signal in observe(data, model, targets, seed, limit):
        truth = data.plays[u]
        friend_counts.append(len(friends))
        reachable.append(sum(a in model.listeners for a in truth) / len(truth))
        lists = {"popularity": model.popular[:k], "friends": model.rank(signal.votes, k),
                 "network": model.rank(model.social_scores(signal, weight), k)}
        for name, predicted in lists.items():
            scores[name].append(metrics(predicted, truth, k))
            catalog[name].update(predicted)
    report = {name: {**averages(vals), "unique_recommended": len(catalog[name])}
              for name, vals in scores.items()}
    intervals = {name: paired_interval([a[0] - b[0] for a, b in zip(scores["network"], scores[name])], seed)
                 for name in ("popularity", "friends")}
    return {"users": len(targets), "without_friends": friend_counts.count(0),
            "mean_friends": fmean(friend_counts), "eligible_truth_fraction": fmean(reachable),
            "scores": report, "paired_precision_differences": intervals}


def evaluate(data, seed=42, k=5):
    users = sorted(data.plays)
    random.Random(seed).shuffle(users)
    train_end, val_end = int(0.7 * len(users)), int(0.85 * len(users))
    train, validation, test = users[:train_end], users[train_end:val_end], users[val_end:]
    model = Recommender(data, train)
    valid = defaultdict(list)
    for u, _, signal in observe(data, model, validation, seed, 3):
        for weight in GRID:
            ranking = model.rank(model.social_scores(signal, weight), k)
            valid[weight].append(metrics(ranking, data.plays[u], k))
    validation_scores = {weight: averages(values) for weight, values in valid.items()}
    # Birincil ölçüt NDCG; eşitlikte daha küçük dolaylı ağırlık.
    best = max(GRID, key=lambda w: (validation_scores[w]["ndcg"], -w))
    return {"seed": seed, "k": k, "train": len(train), "validation": len(validation), "test": len(test),
            "candidate_artists": len(model.popular), "weight": best,
            "validation_grid": validation_scores,
            "test_scenarios": {str(n or "all"): test_scenario(data, model, test, seed, n, k, best)
                               for n in (3, 1, None)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "evaluation.json")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("k pozitif olmalı.")
    result = evaluate(load_data(), args.seed, args.k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

