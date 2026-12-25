"""Ortak veri kümesinin güncel halini çevrimdışı HTML olarak kaydeder."""

import json
from tempfile import NamedTemporaryFile
from pathlib import Path
import networkx as nx
from live_data import snapshot, transaction
from model import ROOT
from app_rank import preview


def rebuild():
    # Tek işlem içinde oku ve yayımla. Eşzamanlı kayıt eski bir HTML ile üzerine yazamaz.
    with transaction() as db:
        data = snapshot(db)
        groups = sorted(
            nx.community.louvain_communities(data.graph, seed=42, weight=None),
            key=lambda group: (-len(group), min(group)),
        )
        membership = {u: i for i, group in enumerate(groups) for u in group}
        payload = {
            "users": [[u, membership[u]] for u in sorted(data.graph)],
            "artists": sorted(data.artists.items()),
            "friends": list(data.graph.edges),
            "plays": [[u, a, n] for u, p in data.plays.items() for a, n in p.items()],
            "favorites": [
                [u, a] for u, choices in data.favorites.items() for a in choices
            ],
            "groups": len(groups),
            "preview": preview(data),
        }
        template = (ROOT / "explorer_template.html").read_text(encoding="utf-8")
        encoded = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")
        ).replace("<", "\\u003c")
        output = ROOT / "LastFM Ag Gezgini.html"
        # Tamamlanmamış HTML tarayıcıya ulaşmasın diye önce geçici dosyayı doldururuz.
        with NamedTemporaryFile(dir=ROOT, suffix=".tmp", delete=False) as temp:
            pending = Path(temp.name)
        try:
            pending.write_text(
                template.replace("__GRAPH_DATA__", encoded), encoding="utf-8"
            )
            pending.replace(output)
        finally:
            pending.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    print(rebuild())
