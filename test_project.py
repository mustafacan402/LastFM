import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import networkx as nx

from evaluate import metrics
from main import parse_friends
from model import ROOT, Dataset, Recommender, load_data


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.data = Dataset(
            nx.Graph([(1, 2), (2, 3), (1, 4)]),
            {1: "A", 2: "B", 3: "C"},
            {1: {1: 100}, 2: {2: 1}, 3: {3: 4}, 4: {1: 1}},
        )
        self.model = Recommender(self.data)

    def test_path_and_scores(self):
        signal = self.model.signals([1])
        self.assertEqual(signal.votes, {1: 1})
        self.assertEqual(signal.indirect, {2: 0.5, 1: 0.5})
        self.assertNotIn(3, signal.indirect)
        self.assertAlmostEqual(sum(self.model.social_scores(signal, 0.6).values()), 1)

    def test_order_duplicates_and_unknown_id(self):
        self.assertEqual(self.model.signals([2, 1, 1]), self.model.signals([1, 2]))
        self.assertEqual(parse_friends("1, 1 2", self.data.graph), [1, 2])
        for invalid in ("1, abc", "1, 99"):
            with self.assertRaises(ValueError):
                parse_friends(invalid, self.data.graph)

    def test_fallback_and_tie(self):
        s = self.model.signals([])
        self.assertEqual(
            self.model.rank(self.model.social_scores(s, 0.6), 20), [1, 2, 3]
        )
        self.assertEqual(self.model.rank({2: 0.5, 1: 0.5}, 3), [1, 2, 3])

    def test_hidden_profile_cannot_affect_any_signal(self):
        train = [1, 2, 4]
        first = Recommender(self.data, train)
        self.data.plays[3] = {999: 10**8}
        second = Recommender(self.data, train)
        self.assertEqual(first.signals([2]), second.signals([2]))
        self.assertEqual(first.popular, second.popular)
        self.assertNotIn(3, second.graph)
        self.assertNotIn(999, second.popular)

    def test_ranking_metrics(self):
        p, r, ndcg = metrics([1, 2, 3], {1, 3, 4, 5}, 3)
        self.assertAlmostEqual(p, 2 / 3)
        self.assertEqual(r, 0.5)
        self.assertTrue(0 < ndcg < 1)

    def test_no_second_hop(self):
        model = Recommender(self.data, [1])
        s = model.signals([1])
        self.assertEqual(model.social_scores(s, 0.6), {1: 1})


class RealDataTests(unittest.TestCase):
    def test_notebook_example(self):
        data = load_data()
        m = Recommender(data)
        s = m.signals(data.graph.neighbors(2))
        self.assertEqual((len(data.graph), data.graph.number_of_edges()), (1892, 12717))
        self.assertEqual(s.votes[72], 9)
        self.assertEqual(m.rank(s.votes, 1), [72])

    def test_validation_weight_in_demo(self):
        from model import DEFAULT_INDIRECT

        result = json.loads(
            (ROOT / "results/evaluation.json").read_text(encoding="utf8")
        )
        if result["seed"] == 42 and result["k"] == 5:
            self.assertEqual(result["weight"], DEFAULT_INDIRECT)

    def test_registration_and_reopening_from_console(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in (
                "main.py",
                "app_rank.py",
                "social.py",
                "profiles.py",
                "artist_study.py",
                "discovery.py",
                "model.py",
                "live_data.py",
                "build_explorer.py",
                "explorer_template.html",
            ):
                shutil.copy(ROOT / name, folder)
            (folder / "results").mkdir()
            shutil.copy(ROOT / "results/policy.json", folder / "results")
            (folder / "data").mkdir()
            for name in ("artists", "user_artists", "user_friends"):
                shutil.copy(ROOT / "data" / (name + ".dat"), folder / "data")
            command = [sys.executable, "-X", "utf8", str(folder / "main.py")]
            opts = dict(text=True, encoding="utf8", capture_output=True, check=True)
            run = subprocess.run(
                command, input="Deneme\n1\n999999\n275,428,2\n", **opts
            )
            self.assertIn("Bilinmeyen", run.stdout)
            self.assertIn("Duran Duran", run.stdout)
            reopened = subprocess.run(command + ["--profil", "2101"], **opts)
            self.assertEqual(
                run.stdout.partition("Ağ gezgini güncellendi")[0].split(
                    "Seçilen arkadaş sayısı:"
                )[-1],
                reopened.stdout.split("Seçilen arkadaş sayısı:")[-1],
            )

            # Sıradaki kullanıcı sanatçı seçtiğinde kendisi hariç ortak zevkli adaylar gelir.
            artist_run = subprocess.run(command, input="Müzik\n2\n51,72\n", **opts)
            self.assertIn("2102", artist_run.stdout)
            self.assertIn("Arkadaş önerileri", artist_run.stdout)
            self.assertIn("Duran Duran", artist_run.stdout)
            self.assertNotIn("Kullanıcı 2102 |", artist_run.stdout)
            # Boş tercihte yalnız beş sanatçı sunulur ve izole kullanıcı kalıcı olur.
            empty_run = subprocess.run(command, input="Boş\n3\n", **opts)
            self.assertIn("2103", empty_run.stdout)
            self.assertEqual(empty_run.stdout.count("[sanatçı "), 5)
            self.assertNotIn("Arkadaş önerileri", empty_run.stdout)
            html = (folder / "LastFM Ag Gezgini.html").read_text(encoding="utf8")
            graph = json.loads(
                html.split('type="application/json">')[1].split("</script>")[0]
            )
            self.assertIn(2103, dict(graph["users"]))
            self.assertIn([2, 2101], graph["friends"])
            self.assertIn([2102, 51], graph["favorites"])


if __name__ == "__main__":
    unittest.main()
