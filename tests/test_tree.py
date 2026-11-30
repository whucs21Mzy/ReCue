"""Pair confidence shares the candidates' writeback and lifetime."""

import heapq
import itertools
import math
import random
import unittest

from recue.tree import Automaton

PROFILE = dict(
    root=[0.5, 0.18, 0.1, 0.06, 0.04, 0.025, 0.015, 0.01],
    copy=[0.4, 0.13, 0.06, 0.03, 0.02, 0.015, 0.01, 0.005],
    unknown=0.001,
)


def configured():
    ac = Automaton(10000)
    ac.init_logits(48, 8)
    ac.set_copy_probability_profiles(**PROFILE)
    ac.set_copy_probability_policy(True)
    ac.set_pair_copy(True)
    return ac


def paths(tree):
    return {tuple(p[: i + 1]) for p in tree.candidates for i in range(len(p))}


def reference(root, rows, pairs):
    pending, selected, expanded = [], {(root,)}, {(root,)}
    order = itertools.count()
    mass = sum(PROFILE["copy"])

    def schedule(path, score):
        token, depth = path[-1], len(path) - 1
        ids, logs = rows[token], [math.log(p) for p in PROFILE["copy" if depth else "root"]]
        if depth and path[-2:] in pairs:
            ids, real = pairs[path[-2:]]
            if token != root and real:
                logs = [p + math.log(mass) for p in real]
        for word, edge in zip(ids, logs):
            heapq.heappush(pending, (-score - edge, next(order), path + (word,)))

    schedule((root,), 0.0)
    while pending and len(selected) < 64:
        negative, _, path = heapq.heappop(pending)
        selected.add(path)
        if path not in expanded:
            expanded.add(path)
            schedule(path, -negative)
    return selected


class PairProbability(unittest.TestCase):
    def test_confidence_and_stale_payload_against_independent_heap(self):
        rng = random.Random(20261105)
        for _ in range(30):
            ac = configured()
            rows = {t: rng.sample(range(48), 8) for t in range(48)}
            ac.update(list(rows), list(rows.values()))
            ac.build()
            pairs = {}
            for _ in range(80):
                previous, token = rng.randrange(48), rng.randrange(48)
                ids = rng.sample(range(48), 8)
                values = [rng.random() + 0.01 for _ in range(8)]
                lp = [math.log(p / sum(values)) for p in values]
                ac.update_pair_rows([previous], [token], [ids], [lp])
                pairs[(previous, token)] = (ids, lp)
            root = rng.randrange(48)
            tree = ac.retrieve(root)
            self.assertEqual(paths(tree), reference(root, rows, pairs))
            self.assertEqual(len(tree.tree_candidates), 64)
            for path in tree.retrieve_indices:
                for depth, node in enumerate(path):
                    self.assertEqual(tree.position_ids[node], depth)
                    self.assertEqual(
                        {i for i, v in enumerate(tree.attn_mask[node]) if v}, set(path[: depth + 1])
                    )
            for key in list(pairs)[:20]:
                ids = rng.sample(range(48), 8)
                ac.update_pair_rows([key[0]], [key[1]], [ids])
                pairs[key] = (ids, [])
            self.assertEqual(paths(ac.retrieve(root)), reference(root, rows, pairs))

    def test_invalid_probabilities_are_rejected(self):
        ac = configured()
        for lp in [
            [[0.0] * 8],
            [[float("nan")] * 8],
            [[float("inf")] * 8],
            [[-0.1] * 8],
            [[-math.log(7)] * 7],
        ]:
            with self.subTest(lp=lp), self.assertRaises(ValueError):
                ac.update_pair_rows([1], [2], [[3] * 8], lp)
        with self.assertRaises(ValueError):
            ac.update_pair_rows([1], [2], [[3] * 8], [[-math.log(8)] * 8] * 2)


if __name__ == "__main__":
    unittest.main()
