"""Tests for set multicover in set_cover.approx_multiuniverse.
"""

import logging
import random
import unittest

from catch.utils import interval
from catch.utils import set_cover


def depth_at(sets, chosen, universe_id, pos):
    """Number of chosen sets that contain pos in universe_id."""
    d = 0
    for set_id in chosen:
        s = sets[set_id].get(universe_id)
        if s is None:
            continue
        intervals = [s] if isinstance(s, tuple) else s.intervals
        if any(a <= pos < b for a, b in intervals):
            d += 1
    return d


def demand_at(spec, pos):
    k = 1
    for a, b, kk in spec:
        if a <= pos < b:
            k = max(k, kk)
    return k


class TestSetMulticover(unittest.TestCase):

    def setUp(self):
        logging.disable(logging.WARNING)

    def tearDown(self):
        logging.disable(logging.NOTSET)

    def solve(self, sets, multiplicity=None, **kwargs):
        sets = {k: {u: (v if isinstance(v, tuple) else
                        interval.IntervalSet(v))
                    for u, v in d.items()} for k, d in sets.items()}
        return sets, set_cover.approx_multiuniverse(
            sets, use_intervalsets=True, multiplicity=multiplicity, **kwargs)

    def test_whole_universe_2x(self):
        sets = {0: {0: (0, 10)}, 1: {0: (0, 10)}, 2: {0: (0, 5)},
                3: {0: (5, 10)}}
        _, chosen = self.solve(sets)
        self.assertEqual(len(chosen), 1)
        _, chosen = self.solve(sets, multiplicity={0: [(0, 10, 2)]})
        self.assertEqual(chosen, {0, 1})

    def test_whole_universe_3x(self):
        sets = {0: {0: (0, 10)}, 1: {0: (0, 10)}, 2: {0: (0, 5)},
                3: {0: (5, 10)}}
        s, chosen = self.solve(sets, multiplicity={0: [(0, 10, 3)]})
        self.assertEqual(chosen, {0, 1, 2, 3})
        for pos in range(10):
            self.assertEqual(depth_at(s, chosen, 0, pos), 3)

    def test_region_only(self):
        # Only [0, 4) needs 3 sets; the rest needs 1
        sets = {0: {0: (0, 20)}, 1: {0: (0, 4)}, 2: {0: (2, 6)},
                3: {0: (0, 3)}, 4: {0: (10, 20)}}
        s, chosen = self.solve(sets, multiplicity={0: [(0, 4, 3)]})
        for pos in range(20):
            self.assertGreaterEqual(depth_at(s, chosen, 0, pos),
                                    3 if pos < 4 else 1)
        self.assertNotIn(4, chosen)

    def test_k1_is_plain_set_cover(self):
        sets = {0: {0: (0, 10)}, 1: {0: (0, 10)}, 2: {0: (0, 5)}}
        _, a = self.solve(sets)
        _, b = self.solve(sets, multiplicity={0: [(0, 10, 1)]})
        self.assertEqual(a, b)

    def test_demand_capped_by_available_sets(self):
        # Demand 5 but only 2 sets cover [0, 10); must terminate with both
        sets = {0: {0: (0, 10)}, 1: {0: (0, 10)}, 2: {0: (10, 12)}}
        s, chosen = self.solve(sets, multiplicity={0: [(0, 12, 5)]})
        self.assertEqual(chosen, {0, 1, 2})

    def test_two_universes_one_multicover(self):
        sets = {0: {0: (0, 10), 1: (0, 10)}, 1: {0: (0, 10)},
                2: {1: (0, 10)}}
        s, chosen = self.solve(sets, multiplicity={1: [(0, 10, 2)]})
        self.assertEqual(chosen, {0, 2})

    def test_partial_coverage_counts_demand_units(self):
        # Total demand = 10 bp * 2 = 20 units; p = 0.5 needs 10 units,
        # which one full-length set gives
        sets = {0: {0: (0, 10)}, 1: {0: (0, 10)}}
        _, chosen = self.solve(sets, multiplicity={0: [(0, 10, 2)]},
                               universe_p={0: 0.5})
        self.assertEqual(len(chosen), 1)
        _, chosen = self.solve(sets, multiplicity={0: [(0, 10, 2)]},
                               universe_p={0: 0.55})
        self.assertEqual(len(chosen), 2)

    def test_ranks_respected(self):
        # Set 2 (rank 1) covers everything but sets 0 and 1 (rank 0) give
        # the 2x cover without it
        sets = {0: {0: (0, 10)}, 1: {0: (0, 10)}, 2: {0: (0, 10)}}
        _, chosen = self.solve(sets, multiplicity={0: [(0, 10, 2)]},
                               ranks={0: 0, 1: 0, 2: 1})
        self.assertEqual(chosen, {0, 1})
        _, chosen = self.solve(sets, multiplicity={0: [(0, 10, 3)]},
                               ranks={0: 0, 1: 0, 2: 1})
        self.assertEqual(chosen, {0, 1, 2})

    def test_multiple_intervals_count_once(self):
        # Set 0 has two overlapping intervals; it still counts once
        sets = {0: {0: [(0, 6), (4, 10)]}, 1: {0: (0, 10)}}
        s, chosen = self.solve(sets, multiplicity={0: [(0, 10, 2)]})
        self.assertEqual(chosen, {0, 1})

    def test_requires_intervalsets(self):
        sets = {0: {0: {1, 2}}}
        with self.assertRaises(ValueError):
            set_cover.approx_multiuniverse(sets,
                                           multiplicity={0: [(0, 3, 2)]})

    def test_invalid_k(self):
        sets = {0: {0: (0, 10)}}
        with self.assertRaises(ValueError):
            self.solve(sets, multiplicity={0: [(0, 10, 0)]})

    def test_random_instances_meet_capped_demand(self):
        rng = random.Random(7)
        for trial in range(60):
            n_univ = rng.randint(1, 3)
            length = rng.randint(30, 120)
            sets = {}
            for set_id in range(rng.randint(5, 40)):
                d = {}
                for u in range(n_univ):
                    if rng.random() < 0.7:
                        ivs = []
                        for _ in range(rng.randint(1, 2)):
                            a = rng.randint(0, length - 1)
                            ivs.append((a, min(length,
                                               a + rng.randint(1, 30))))
                        d[u] = ivs[0] if len(ivs) == 1 else ivs
                if d:
                    sets[set_id] = d
            if not sets:
                continue
            mult = {}
            for u in range(n_univ):
                spec = []
                for _ in range(rng.randint(0, 3)):
                    a = rng.randint(0, length - 1)
                    spec.append((a, min(length, a + rng.randint(1, 40)),
                                 rng.randint(1, 5)))
                mult[u] = spec
            ranks = {set_id: rng.randint(0, 2) for set_id in sets}
            s, chosen = self.solve(sets, multiplicity=mult, ranks=ranks)
            for u in range(n_univ):
                for pos in range(length):
                    avail = depth_at(s, set(s.keys()), u, pos)
                    if avail == 0:
                        continue
                    need = min(demand_at(mult[u], pos), avail)
                    self.assertGreaterEqual(depth_at(s, chosen, u, pos),
                                            need)

    def test_random_instances_unchanged_without_multiplicity(self):
        rng = random.Random(11)
        for trial in range(40):
            length = rng.randint(30, 100)
            sets = {}
            for set_id in range(rng.randint(5, 30)):
                a = rng.randint(0, length - 1)
                sets[set_id] = {0: (a, min(length, a + rng.randint(1, 25)))}
            _, a = self.solve(sets)
            _, b = self.solve(sets, multiplicity={0: [(0, length, 1)]})
            _, c = self.solve(sets, multiplicity={})
            self.assertEqual(a, b)
            self.assertEqual(a, c)


class TestDepthHelpers(unittest.TestCase):

    def test_intervals_with_min_depth(self):
        out = set_cover._intervals_with_min_depth(
            [(0, 10), (5, 15), (8, 12)], 3)
        self.assertEqual(interval.IntervalSet(out[2]).intervals,
                         ((5, 12),))
        self.assertEqual(interval.IntervalSet(out[3]).intervals,
                         ((8, 10),))


if __name__ == '__main__':
    unittest.main()
