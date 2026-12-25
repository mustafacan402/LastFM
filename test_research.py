import unittest
import numpy as np
import networkx as nx
from model import Dataset, load_data
from social import Social, recommend, bucket, blend
from artist_study import split, evaluate
from links import split as split_edges, sample
from profiles import transform
from discovery import suggest
from app_rank import config


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.d = Dataset(
            nx.path_graph(range(1, 8)),
            dict(enumerate("abcdefgh", 1)),
            {i: {i: i + 1, 8: 1} for i in range(1, 8)},
        )
        self.m = Social(self.d, range(1, 7))

    def test_buckets(self):
        self.assertEqual(
            bucket([0, 1, 2, 4, 5, 9, 10, 40]).tolist(), [0, 1, 2, 2, 3, 3, 4, 4]
        )

    def test_live_equals_experiment(self):
        for f in [[], [1], [1, 2], [2, 3, 4, 5, 6]]:
            policy = config()["artist"]
            order, _, (a, g) = recommend(self.m, f, policy)
            edges = self.m.links([f])
            d, h = self.m.signals(edges)
            c = self.m.communities(edges[0], self.m.groups())
            for rank, v in enumerate(order):
                p, r, n = evaluate(
                    self.m, [{v}], [d, h, c], [[(1 - g) * (1 - a), (1 - g) * a, g]]
                )[0, 0]
                self.assertAlmostEqual(p, 0.2)
                self.assertAlmostEqual(n, 1 / np.log2(2 + rank))

    def test_excluded_user(self):
        before = recommend(self.m, [1, 3], config()["artist"])[0]
        self.d.plays[7] = {4: 9999999}
        after = Social(self.d, range(1, 7))
        self.assertEqual(before, recommend(after, [1, 3], config()["artist"])[0])
        self.assertNotIn(7, after.popular)

    def test_fallback(self):
        self.assertEqual(recommend(self.m, [], config()["artist"])[0], [8, 1, 2, 3, 4])
        np.testing.assert_allclose(
            blend(np.array([1.0]), np.array([0.0]), np.array([0.0]), 1, 0), [1]
        )

    def test_normalization(self):
        for norm in ["l1", "l2", "max"]:
            values = transform(self.m.x, "log", norm).toarray()
            np.testing.assert_allclose(
                np.linalg.norm(values, {"l1": 1, "l2": 2, "max": np.inf}[norm], axis=1),
                1,
            )

    def test_outer_folds(self):
        tested = []
        for j in range(5):
            a, b, c = map(set, split(range(1892), j))
            self.assertFalse(a & b or a & c or b & c)
            tested.extend(c)
        self.assertEqual(sorted(tested), list(range(1892)))

    def test_hard_negatives_and_masking(self):
        users, adj, tr, te, g = split_edges(load_data(), 401)
        for i, j in np.vstack([tr, te]):
            self.assertFalse(g.has_edge(users[i], users[j]))
        from scipy.sparse import csr_matrix

        a = csr_matrix(nx.to_numpy_array(g, nodelist=users))
        allowed = (a @ a.T).toarray() > 0
        sets = sample(np.random.default_rng(5), adj, tr, te, allowed)
        for pairs, y in sets:
            self.assertTrue(allowed[tuple(pairs.T)].all())
            np.testing.assert_array_equal(adj[tuple(pairs.T)], y)
        self.assertFalse(set(map(tuple, sets[0][0])) & set(map(tuple, sets[1][0])))

    def test_person_suggestions(self):
        d = load_data()
        d.favorites[2] = {51, 72}
        candidates, method = suggest(d, 2, 5, "tags")
        self.assertEqual(method, "tags")
        self.assertEqual(len(candidates), 5)
        self.assertTrue(all(v != 2 and v not in d.graph[2] for v, _ in candidates))
