"""Shared explanations for the console and offline explorer."""

import json
from model import ROOT
from profiles import transform
from social import Social, recommend


def config():
    return json.loads((ROOT / "results/policy.json").read_text(encoding="utf8"))


def display(data, friends, k, uid=None):
    # Exclude the target even when reopening an existing profile with observed plays.
    model = Social(data, set(data.graph) - {uid})
    model.log = transform(model.x, "log", config()["norm"])
    order, (d, h, c, s), (a, g) = recommend(model, friends, config()["artist"], k)
    print(f"Seçilen arkadaş sayısı: {len(friends)}")
    if not friends:
        print("Arkadaş seçilmedi. Sanatçılar farklı dinleyici sayısına göre sıralandı.")
    else:
        print(
            f"İkinci halka: {a:.0%} (sosyal puan içinde) | Ortak ağ topluluğu: {g:.0%}"
        )
    for i, v in enumerate(order, 1):
        if s[v] > 0:
            count = sum(
                v in data.plays.get(u, {}) or v in data.favorites.get(u, set())
                for u in friends
            )
            why = f"{count} arkadaş | doğrudan {d[v]:.5f}, çevre {h[v]:.5f}, topluluk {c[v]:.5f} | puan {s[v]:.5f}"
        else:
            why = f"genel popülerlik, {int(model.pop[v])} dinleyici"
        print(f"{i:2}. {data.artists[v]} [sanatçı {v}] — {why}")


def preview(data):
    # One-friend scenario: the selected node is the known friend, not the target.
    import numpy as np

    m = Social(data, data.graph)
    m.log = transform(m.x, "log", config()["norm"])
    a, g = config()["artist"]["1"]
    labels = m.groups()
    items = {}
    for start in range(0, len(m.users), 64):
        batch = m.users[start : start + 64]
        edges = m.links([[u] for u in batch])
        d, h = m.signals(edges)
        c = m.communities(edges[0], labels)
        from social import blend

        for j, u in enumerate(batch):
            channels = [s.getrow(j).toarray()[0] for s in [d, h, c]]
            scores = blend(*channels, a, g)
            if not scores.any():
                continue
            top = np.argsort(-scores, kind="stable")[:3]
            items[u] = [
                [int(v), *[round(z[v], 6) for z in [*channels, scores]]]
                for v in top
                if scores[v] > 0
            ]
    return dict(alpha=a, gamma=g, items=items)


def profile(data, uid, k):
    from discovery import suggest

    choices = data.favorites.get(uid, set())
    friends = sorted(data.graph[uid])
    if not choices:
        display(data, friends, k if friends else 5, uid)
        return
    method = config()["friends"]["2" if len(choices) < 4 else "5"]
    candidates, method = suggest(data, uid, k, method)
    print(
        "Arkadaş önerileri |",
        method,
        "| Seçimler:",
        ", ".join(data.artists[v] for v in sorted(choices)),
    )
    if not candidates:
        print("Benzer profil bulunamadı.")
    for u, score in candidates:
        common = choices & (set(data.plays.get(u, {})) | set(data.favorites.get(u, ())))
        why = ", ".join(data.artists[v] for v in sorted(common)) or "ortak etiketler"
        print(f"Kullanıcı {u} | Benzerlik {score:.3f} | {why}")


def bridges(data, k, uid):
    rows = json.loads((ROOT / "results/network.json").read_text(encoding="utf8"))[
        "bridges"
    ]
    # Original research audience only; personalize by matching the community of a legacy user.
    if uid is not None:
        from profiles import partition
        from model import load_data

        base = load_data()
        ids = sorted(base.graph)
        lab = dict(zip(ids, partition(base.graph, ids)[0]))
        groups = (
            {lab[uid]} if uid in lab else {lab[v] for v in data.graph[uid] if v in lab}
        )
        if not groups:
            raise ValueError("Keşif için kaynak ağda bir arkadaş gerekli.")
        played = set(data.plays.get(uid, {})) | set(data.favorites.get(uid, ()))
        local = {a for u in ids if lab[u] in groups for a in base.plays[u]}
        rows = [r for r in rows if r["id"] in local - played]
    for r in [v for v in rows if v["listeners"] >= 30][:k]:
        print(
            f"{r['name']} [{r['id']}] | {r['listeners']} dinleyici, {r['groups']} topluluk | z={r['z']:.2f}"
        )
