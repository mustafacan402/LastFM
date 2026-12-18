"""Konsol ve gezginin ortak, kalıcı veri kümesi."""
import json
import sqlite3
from contextlib import contextmanager

import networkx as nx
from model import ROOT, Dataset, load_data

DATABASE = ROOT / "profiles.sqlite3"


@contextmanager
def transaction():
    # Aynı anda iki kayıt açılırsa ikinci işlem ilkini bekler. Böylece ID çakışmaz.
    db = sqlite3.connect(DATABASE, timeout=60)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='users'").fetchone():
            initialize(db)
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def initialize(db):
    # Ham tabloları bir kez aktarırız. Yeni ve eski kullanıcılar aynı users tablosunda yaşar.
    data = load_data()
    db.execute("CREATE TABLE users(id INTEGER PRIMARY KEY, name TEXT, legacy_id INTEGER UNIQUE)")
    db.execute("CREATE TABLE artists(id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
    db.execute("CREATE TABLE friendships(u INTEGER REFERENCES users, v INTEGER REFERENCES users, PRIMARY KEY(u,v), CHECK(u<v))")
    db.execute("CREATE TABLE listening(u INTEGER REFERENCES users, a INTEGER REFERENCES artists, plays INTEGER NOT NULL, PRIMARY KEY(u,a))")
    db.execute("CREATE TABLE favorites(u INTEGER REFERENCES users, a INTEGER REFERENCES artists, PRIMARY KEY(u,a))")
    db.executemany("INSERT INTO users(id) VALUES (?)", ((u,) for u in data.graph))
    db.executemany("INSERT INTO artists VALUES (?,?)", data.artists.items())
    db.executemany("INSERT INTO friendships VALUES (?,?)", (sorted(pair) for pair in data.graph.edges))
    db.executemany("INSERT INTO listening VALUES (?,?,?)",
                   ((u,a,n) for u, profile in data.plays.items() for a,n in profile.items()))
    # Eski sürümde oluşturulan profillerin adını, eski numarasını ve arkadaşlarını koruruz.
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='profiles'").fetchone():
        for old_id, name, friends in db.execute("SELECT id,name,friends FROM profiles ORDER BY id"):
            insert_user(db, name, json.loads(friends), [], old_id)


def insert_user(db, name, friends, artists, legacy_id=None):
    if not name.strip():
        raise ValueError("Profil adı boş olamaz.")
    # SQLite INTEGER PRIMARY KEY, var olan en büyük kullanıcı ID'sinin bir fazlasını verir.
    uid = db.execute("INSERT INTO users(name,legacy_id) VALUES (?,?)",
                     (name.strip(), legacy_id)).lastrowid
    db.executemany("INSERT INTO friendships VALUES (?,?)", (sorted((uid,v)) for v in set(friends)))
    # Beğeni bir çalma sayısı değildir. Bu yüzden ayrı bir bağlantı olarak saklanır.
    db.executemany("INSERT INTO favorites VALUES (?,?)", ((uid,a) for a in set(artists)))
    return uid


def snapshot(db):
    # İzole kullanıcılar da görünmeli. Grafı kurarken önce tüm kullanıcıları ekleriz.
    graph = nx.Graph()
    graph.add_nodes_from(u for u, in db.execute("SELECT id FROM users"))
    graph.add_edges_from(db.execute("SELECT u,v FROM friendships"))
    plays, favorites = {}, {}
    for u,a,n in db.execute("SELECT u,a,plays FROM listening"):
        plays.setdefault(u,{})[a] = n
    for u,a in db.execute("SELECT u,a FROM favorites"):
        favorites.setdefault(u,set()).add(a)
    return Dataset(graph, dict(db.execute("SELECT id,name FROM artists")), plays, favorites)


def read_user(db, identifier):
    # Eski --profil numaraları da yeni ortak ID'ye çözülebilir.
    row = db.execute("SELECT id,name FROM users WHERE name IS NOT NULL AND (id=? OR legacy_id=?) "
                     "ORDER BY (id=?) DESC LIMIT 1", (identifier,identifier,identifier)).fetchone()
    if not row:
        raise ValueError("Kayıtlı profil bulunamadı.")
    return row

