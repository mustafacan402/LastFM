"""HetRec arkadaşlık grafından sanatçı profili gözlenmeyen bir kullanıcı için sanatçı sıralama."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
# Doğrulama deneyinde kullanılan seçenekler evaluate.py içinde tanımlıdır.
DEFAULT_INDIRECT = 0.6


def rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} beklenen sütunları içermiyor: {fields}")
        for row in reader:
            yield tuple(row[field] for field in fields)


@dataclass
class Dataset:
    graph: nx.Graph
    artists: dict[int, str]
    plays: dict[int, dict[int, int]]
    # Açıkça seçilen favorileri gerçek dinleme kayıtlarından ayrı tutuyoruz.
    favorites: dict[int, set[int]] = field(default_factory=dict)


def load_data(directory=DATA):
    artists = {}
    for raw_id, name in rows(directory / "artists.dat", ("id", "name")):
        artist = int(raw_id)
        if not name or artist in artists:
            raise ValueError(f"Geçersiz sanatçı kaydı: {raw_id}")
        artists[artist] = name

    graph = nx.Graph()
    seen = set()
    for raw_user, raw_friend in rows(
        directory / "user_friends.dat", ("userID", "friendID")
    ):
        u, v = int(raw_user), int(raw_friend)
        if u == v or (u, v) in seen:
            raise ValueError(f"Yinelenen arkadaşlık veya öz döngü: {u}, {v}")
        seen.add((u, v))
        graph.add_edge(u, v)
    if any((v, u) not in seen for u, v in seen):
        raise ValueError("Karşılıklı arkadaşlık satırı eksik.")

    plays = defaultdict(dict)
    for user, artist, weight in rows(
        directory / "user_artists.dat", ("userID", "artistID", "weight")
    ):
        u, a, count = int(user), int(artist), int(weight)
        if a not in artists or count <= 0 or a in plays[u]:
            raise ValueError(f"Geçersiz dinleme kaydı: {u}, {a}, {count}")
        plays[u][a] = count
    if not plays:
        raise ValueError("Dinleme kaydı bulunamadı.")
    graph.add_nodes_from(plays)
    return Dataset(graph, artists, dict(plays))


def distribute(scores):
    total = sum(scores.values())
    return {key: value / total for key, value in scores.items()} if total else {}


@dataclass
class Signals:
    direct: Counter
    indirect: Counter
    votes: Counter


class Recommender:
    def __init__(self, data, training_users=None):
        users = set(data.graph) if training_users is None else set(training_users)
        self.graph = data.graph.subgraph(users).copy()
        self.profiles = {}
        self.listeners = Counter()
        for user in sorted(users):
            plays = data.plays.get(user, {})
            if not plays:
                # Sanatçı profili gözlenmeyen arkadaşların beğenileri eşit ağırlık taşır.
                liked = data.favorites.get(user, set())
                if liked:
                    self.profiles[user] = {a: 1 / len(liked) for a in liked}
                continue
            weights = distribute({a: math.log1p(n) for a, n in plays.items()})
            # Her kullanıcı eşit kütle taşır. Yarısı kapsama, yarısı dinleme yoğunluğu.
            self.profiles[user] = {
                a: (1 / len(plays) + w) / 2 for a, w in weights.items()
            }
            self.listeners.update(plays.keys())
        self.popular = sorted(self.listeners, key=lambda a: (-self.listeners[a], a))

    def signals(self, friends):
        seeds = sorted(set(friends))
        if any(u not in self.graph for u in seeds):
            raise ValueError(
                "Seçilen arkadaşlardan biri kullanıcı grafında bulunamadı."
            )
        direct, votes, neighbors = Counter(), Counter(), Counter()
        excluded = set(seeds)
        for u in seeds:
            profile = self.profiles.get(u, {})
            direct.update(profile)
            votes.update(profile.keys())
            others = [
                v for v in self.graph[u] if v not in excluded and v in self.profiles
            ]
            for v in others:
                neighbors[v] += 1 / len(others)
        indirect = Counter()
        for v, weight in sorted(neighbors.items()):
            for a, score in self.profiles[v].items():
                indirect[a] += weight * score
        return Signals(
            Counter(distribute(direct)), Counter(distribute(indirect)), votes
        )

    def social_scores(self, signals, indirect_weight):
        if not 0 <= indirect_weight <= 1:
            raise ValueError("Dolaylı ağırlık [0, 1] aralığında olmalı.")
        if not signals.direct:
            return signals.indirect
        if not signals.indirect:
            return signals.direct
        result = Counter(
            {a: (1 - indirect_weight) * s for a, s in signals.direct.items()}
        )
        result.update({a: indirect_weight * s for a, s in signals.indirect.items()})
        return result

    def rank(self, scores, k):
        if k <= 0:
            raise ValueError("Öneri sayısı pozitif olmalı.")
        # Eşitlikte küçük sanatçı kimliği önce gelir.
        top = sorted(
            (a for a in scores if scores[a] > 0), key=lambda a: (-scores[a], a)
        )[:k]
        if len(top) < k:
            selected = set(top)
            for artist in self.popular:
                if artist not in selected:
                    top.append(artist)
                    if len(top) == k:
                        break
        return top
