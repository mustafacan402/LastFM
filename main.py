"""Last.fm sosyal müzik keşfi • Türkçe konsol uygulaması."""

import argparse
from app_rank import display, profile as display_profile, bridges
import re
import sqlite3
import sys

import networkx as nx

from model import DATA
from live_data import transaction, snapshot, insert_user, read_user
from build_explorer import rebuild


def parse_friends(value, graph):
    try:
        friends = sorted(
            {int(item) for item in re.split(r"[,\s]+", value.strip()) if item}
        )
    except ValueError:
        raise ValueError(
            "Kimlikleri virgül veya boşlukla ayrılmış sayısal ID olarak girin."
        ) from None
    unknown = [str(u) for u in friends if u not in graph]
    if unknown:
        raise ValueError("Bilinmeyen ID: " + ", ".join(unknown))
    return friends


def register(data, k):
    name = input("Yeni dinleyici — profil adı: ").strip()
    while not name:
        name = input("Bir profil adı girin: ").strip()
    print(
        "1 — Arkadaş seç ve sanatçı önerisi al\n2 — Sevdiğin sanatçıları seç ve arkadaş önerisi al\n3 — Tercihsiz devam et (en popüler 5 sanatçı)"
    )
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
                for i in ids[start : start + 25]:
                    print(i, data.artists[i] if artist_mode else "")
                start = start + 25 if start + 25 < len(ids) else 0
                continue
            if artist_mode and raw.casefold().startswith("ara "):
                matches = [
                    i for i in ids if raw[4:].casefold() in data.artists[i].casefold()
                ]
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
        print(
            f"Kayıt tamamlandı. Gezgin güncellenemedi: {error}. build_explorer.py ile tekrar oluşturabilirsiniz."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--arkadas", metavar="ID,ID", help="Kayıt oluşturmadan öneri al"
    )
    actions.add_argument("--profil", type=int, help="Kaydedilmiş yerel profil numarası")
    actions.add_argument(
        "--kullanicilar", action="store_true", help="Seçilebilen tüm kaynak ID'leri"
    )
    actions.add_argument(
        "--aday", type=int, help="Mevcut kullanıcı için bağlantı tahmini"
    )
    actions.add_argument(
        "--kopru",
        type=int,
        nargs="?",
        const=0,
        help="Köprü sanatçıları keşfet (isteğe bağlı kullanıcı ID)",
    )
    actions.add_argument(
        "--ozet", action="store_true", help="Arkadaşlık ve dinleme ağı ölçüleri"
    )
    parser.add_argument("--k", type=int, default=5, help="Öneri sayısı (varsayılan 5)")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("k pozitif olmalı.")
    with transaction() as db:
        data = snapshot(db)
    if args.aday is not None:
        if args.aday not in data.graph or not data.graph.degree(args.aday):
            parser.error("Ağda en az bir arkadaşı olan bir kullanıcı seçin.")
        if not (DATA / "user_taggedartists.dat").exists():
            parser.error("Bağlantı modeli için user_taggedartists.dat dosyası gerekli.")
        from links import suggest

        print("Aday puanı bir arkadaşlık olasılığı değildir.")
        for u, score, count in suggest(data, args.aday, args.k):
            print(f"Kullanıcı {u} | puan {score:.4f} | ortak arkadaş {count}")
    elif args.kopru is not None:
        if args.kopru and args.kopru not in data.graph:
            parser.error("Bilinmeyen kullanıcı")
        bridges(data, args.k, args.kopru or None)
    elif args.ozet:
        g = data.graph
        components = sorted(nx.connected_components(g), key=len, reverse=True)
        print(
            f"Kullanıcı: {len(g)} | Sanatçı: {len(data.artists)} | Dinleme kenarı: "
            f"{sum(map(len, data.plays.values()))}"
        )
        print(
            f"Arkadaşlık: {g.number_of_edges()} | Bileşen: {len(components)} | "
            f"En büyük bileşen: {len(components[0])}"
        )
        print(
            f"Ortalama derece: {2 * g.number_of_edges() / len(g):.4f} | "
            f"Yoğunluk: {nx.density(g):.5f} | Ortalama kümeleme: {nx.average_clustering(g):.5f}"
        )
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
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except (ValueError, OSError, sqlite3.Error) as error:
        sys.exit(f"Hata: {error}")
    except (EOFError, KeyboardInterrupt):
        sys.exit("\nOturum kapatıldı.")
