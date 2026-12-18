"""Last.fm sosyal müzik keşfi • Türkçe konsol uygulaması."""
import argparse
import math
import re
import sqlite3
import sys

import networkx as nx

from model import DEFAULT_INDIRECT, Recommender
from live_data import transaction, snapshot, insert_user, read_user
from build_explorer import rebuild

def parse_friends(value, graph):
    try:
        friends = sorted({int(item) for item in re.split(r"[,\s]+", value.strip()) if item})
    except ValueError:
        raise ValueError("Kimlikleri virgül veya boşlukla ayrılmış sayısal ID olarak girin.") from None
    unknown = [str(u) for u in friends if u not in graph]
    if unknown:
        raise ValueError("Bilinmeyen ID: " + ", ".join(unknown))
    return friends


def display(data, friends, k):
    model = Recommender(data)
    signals = model.signals(friends)
    scores = model.social_scores(signals, DEFAULT_INDIRECT)
    print(f"\nSeçilen arkadaş sayısı: {len(friends)}")
    if not friends:
        print("Arkadaş seçilmedi. Sanatçılar farklı dinleyici sayısına göre sıralandı.")
    for i, a in enumerate(model.rank(scores, k), 1):
        supporters = [str(u) for u in friends if a in model.profiles.get(u, {})]
        if a not in scores:
            why = f"genel popülerlik, {model.listeners[a]} dinleyici"
        else:
            reason = f"seçilen {len(supporters)} arkadaştan destek"
            if supporters:
                reason += " (ID " + ", ".join(supporters) + ")"
            if signals.indirect[a]:
                reason += ", arkadaş çevresinde de dinleniyor" if supporters else ", ikinci halkadan öneri"
            why = f"{reason} | ağ puanı {scores[a]:.5f}"
        print(f"{i:2}. {data.artists[a]} [sanatçı {a}] — {why}")


def display_profile(data, uid, k):
    # Arkadaş seçenler sosyal sanatçı sıralamasını, favori seçenler ortak zevk sıralamasını alır.
    choices = data.favorites.get(uid, set())
    friends = sorted(data.graph[uid])
    if not choices:
        display(data, friends, k if friends else 5)
        return
    candidates = []
    for other in data.graph:
        if other == uid or data.graph.has_edge(uid, other):
            continue
        taste = set(data.plays.get(other, {})) | data.favorites.get(other, set())
        common = choices & taste
        if common:
            # Kosinüs iki kümenin büyüklüğünü de hesaba katar. Eşit puanda ID belirleyicidir.
            score = len(common) / math.sqrt(len(choices) * len(taste))
            candidates.append((-score, other, common))
    if not candidates:
        print("Bu sanatçılar için ortak tercihi olan bir arkadaş adayı bulunamadı.")
    else:
        print("Arkadaş önerileri")
    for score, other, common in sorted(candidates)[:k]:
        names = ", ".join(data.artists[a] for a in sorted(common))
        print(f"Kullanıcı {other} | Benzerlik {-score:.3f} | Ortak sanatçılar: {names}")


def register(data, k):
    name = input("Yeni dinleyici — profil adı: ").strip()
    while not name:
        name = input("Bir profil adı girin: ").strip()
    print("1 — Arkadaş seç ve sanatçı önerisi al\n2 — Sevdiğin sanatçıları seç ve arkadaş önerisi al\n3 — Tercihsiz devam et (en popüler 5 sanatçı)")
    mode = input("Seçim [1/2/3]: ").strip()
    while mode not in ("1", "2", "3", ""):
        mode = input("Lütfen 1, 2 veya 3 girin: ").strip()
    friends, favorites = [], []
    if mode in ("1", "2"):
        # Tür seçimi ID çakışmalarını önler. Sanatçı menüsünde isimle arama da yapılabilir.
        artist_mode = mode == "2"
        catalog = data.artists if artist_mode else data.graph
        ids = sorted(catalog)
        start = 0
        print("Örnek ID’ler:", ", ".join(map(str, ids[:10])))
        print("Listelemek için liste, tercihsiz devam için Enter.")
        if artist_mode:
            print("İsimle aramak için örneğin ara Madonna yazın.")
        while True:
            raw = input("ID seçimi (virgülle ayırın): ").strip()
            if raw.casefold() == "liste":
                for i in ids[start:start+25]:
                    print(i, data.artists[i] if artist_mode else "")
                start = start + 25 if start + 25 < len(ids) else 0
                continue
            if artist_mode and raw.casefold().startswith("ara "):
                matches = [i for i in ids if raw[4:].casefold() in data.artists[i].casefold()]
                for i in matches[:30]:
                    print(i, data.artists[i])
                if not matches:
                    print("Eşleşme bulunamadı.")
                continue
            try:
                selected = parse_friends(raw, catalog)
                if artist_mode:
                    favorites = selected
                else:
                    friends = selected
                break
            except ValueError as error:
                print(error)
    # Kullanıcı, arkadaşlıklar ve tercihler birlikte kalıcılaşır.
    with transaction() as db:
        uid = insert_user(db, name, friends, favorites)
        data = snapshot(db)
    print(f"{name}, kalıcı kullanıcı ID’niz: {uid}")
    display_profile(data, uid, k)
    try:
        rebuild()
        print("Ağ gezgini güncellendi. Açık sayfayı yenileyebilirsiniz.")
    except (OSError, sqlite3.Error) as error:
        print(f"Kayıt tamamlandı. Gezgin güncellenemedi: {error}. build_explorer.py ile tekrar oluşturabilirsiniz.")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--arkadas", metavar="ID,ID", help="Kayıt oluşturmadan öneri al")
    actions.add_argument("--profil", type=int, help="Kaydedilmiş yerel profil numarası")
    actions.add_argument("--kullanicilar", action="store_true", help="Seçilebilen tüm kaynak ID'leri")
    actions.add_argument("--ozet", action="store_true", help="Arkadaşlık ve dinleme ağı ölçüleri")
    parser.add_argument("--k", type=int, default=5, help="Öneri sayısı (varsayılan 5)")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("k pozitif olmalı.")
    with transaction() as db:
        data = snapshot(db)
    if args.ozet:
        g = data.graph
        components = sorted(nx.connected_components(g), key=len, reverse=True)
        print(f"Kullanıcı: {len(g)} | Sanatçı: {len(data.artists)} | Dinleme kenarı: "
              f"{sum(map(len, data.plays.values()))}")
        print(f"Arkadaşlık: {g.number_of_edges()} | Bileşen: {len(components)} | "
              f"En büyük bileşen: {len(components[0])}")
        print(f"Ortalama derece: {2 * g.number_of_edges() / len(g):.4f} | "
              f"Yoğunluk: {nx.density(g):.5f} | Ortalama kümeleme: {nx.average_clustering(g):.5f}")
    elif args.kullanicilar:
        print(" ".join(map(str, sorted(data.graph))))
    elif args.profil is not None:
        with transaction() as db:
            uid, name = read_user(db, args.profil)
        print("Profil:", name, "| ID:", uid)
        display_profile(data, uid, args.k)
    elif args.arkadas is not None:
        display(data, parse_friends(args.arkadas, data.graph), args.k)
    else:
        register(data, args.k)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, sqlite3.Error) as error:
        sys.exit(f"Hata: {error}")
    except (EOFError, KeyboardInterrupt):
        sys.exit("\nOturum kapatıldı.")

