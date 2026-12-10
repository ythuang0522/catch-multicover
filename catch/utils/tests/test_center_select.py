"""Tests for center_select.
"""

from collections import OrderedDict
import random
import unittest

import numpy as np

from catch.utils import center_select


def random_seq(n, rng):
    return ''.join(rng.choice('ACGT') for _ in range(n))


def substitute(s, positions):
    out = list(s)
    for p in positions:
        out[p] = {'A': 'C', 'C': 'G', 'G': 'T', 'T': 'A'}[out[p]]
    return ''.join(out)


def spread(start, end, k):
    """k positions spread evenly over [start, end)."""
    return [start + int((i + 0.5) * (end - start) / k) for i in range(k)]


class TestMismatchProfile(unittest.TestCase):

    def test_substitutions(self):
        p, ncols = center_select.mismatch_profile('ACGTACGT', 'ACCTACGA')
        self.assertEqual(list(p), [0, 0, 1, 0, 0, 0, 0, 1])
        self.assertEqual(ncols, 8)

    def test_indels_counted(self):
        # Base deleted in b, and a base inserted in b
        p, _ = center_select.mismatch_profile('ACGT-ACGT', 'AC-TTACGT')
        self.assertEqual(list(p), [0, 0, 1, 1, 0, 0, 0, 0])

    def test_indels_ignored(self):
        p, _ = center_select.mismatch_profile('ACGT-ACGT', 'AC-TTACGT',
                                              count_indels=False)
        self.assertEqual(list(p), [0, 0, 0, 0, 0, 0, 0, 0])

    def test_end_gaps_not_counted(self):
        p, ncols = center_select.mismatch_profile('ACGTACGT', '--GTAC--')
        self.assertEqual(list(p), [0, 0, 0, 0])
        self.assertEqual(ncols, 4)


class TestMaxWindow(unittest.TestCase):

    def test_window(self):
        p = np.array([1, 0, 0, 1, 1, 0, 0, 0])
        self.assertEqual(center_select.max_window_mismatches(p, 3), 2)
        self.assertEqual(center_select.max_window_mismatches(p, 8), 3)

    def test_short_overlap_scaled(self):
        p = np.array([1, 0, 0, 0])
        self.assertEqual(center_select.max_window_mismatches(p, 8), 2)


class TestSelectCenters(unittest.TestCase):

    def setUp(self):
        self.rng = random.Random(7)
        self.c = random_seq(600, self.rng)

    def test_radius_boundary_per_window(self):
        # 12 mismatches inside one 120-nt window: inside the 10% ball.
        # 13 inside one window: outside, although overall divergence is
        # only 13/600 = 2.2%
        seqs = OrderedDict([
            ('center', self.c),
            ('m12', substitute(self.c, spread(240, 360, 12))),
            ('m13', substitute(self.c, spread(240, 360, 13))),
        ])
        centers, rows = center_select.select_centers(seqs, radius=0.10,
                                                     window=120,
                                                     processes=1)
        assign = {r['member']: r['center'] for r in rows}
        self.assertIn('center', centers)
        self.assertEqual(assign['m12'], 'center')
        self.assertNotEqual(assign['m13'], 'center')

    def test_whole_gene_within_but_window_over(self):
        # 24 mismatches over 600 nt (4%) but all in one 120-nt window
        seqs = OrderedDict([
            ('center', self.c),
            ('local', substitute(self.c, spread(0, 120, 24))),
        ])
        centers, rows = center_select.select_centers(seqs, radius=0.10,
                                                     window=120,
                                                     processes=1)
        self.assertEqual(len(centers), 2)

    def test_medoid_is_chosen(self):
        # Members each differ from 'mid' at different positions, so 'mid'
        # has the smallest sum of distances
        seqs = OrderedDict([('a', substitute(self.c, spread(0, 600, 5)))])
        seqs['mid'] = self.c
        seqs['b'] = substitute(self.c, spread(3, 600, 5))
        seqs['d'] = substitute(self.c, spread(7, 600, 5))
        centers, rows = center_select.select_centers(seqs, radius=0.10,
                                                     processes=1)
        self.assertEqual(list(centers), ['mid'])
        self.assertTrue(all(r['center'] == 'mid' for r in rows))

    def test_distant_members_form_own_ball(self):
        other = random_seq(600, self.rng)
        seqs = OrderedDict([
            ('c1', self.c),
            ('c1b', substitute(self.c, spread(0, 600, 10))),
            ('c2', other),
            ('c2b', substitute(other, spread(0, 600, 10))),
        ])
        for strategy in ('medoid', 'greedy'):
            centers, rows = center_select.select_centers(
                seqs, radius=0.10, strategy=strategy, processes=1)
            self.assertEqual(len(centers), 2)
            assign = {r['member']: r['center'] for r in rows}
            self.assertEqual(assign['c1'], assign['c1b'])
            self.assertEqual(assign['c2'], assign['c2b'])
            self.assertNotEqual(assign['c1'], assign['c2'])

    def test_radius_zero_keeps_distinct_sequences(self):
        seqs = OrderedDict([
            ('a', self.c),
            ('a_copy', self.c),
            ('b', substitute(self.c, [10])),
        ])
        centers, rows = center_select.select_centers(seqs, radius=0.0,
                                                     processes=1)
        self.assertEqual(len(centers), 2)
        assign = {r['member']: r['center'] for r in rows}
        self.assertEqual(assign['a_copy'], 'a')

    def test_every_member_within_radius_of_its_center(self):
        seqs = OrderedDict()
        for i in range(12):
            k = self.rng.randint(0, 40)
            seqs['s%d' % i] = substitute(
                self.c, sorted(self.rng.sample(range(600), k)))
        for strategy in ('medoid', 'greedy'):
            centers, rows = center_select.select_centers(
                seqs, radius=0.05, strategy=strategy, processes=1)
            for r in rows:
                self.assertLessEqual(r['max_window_mismatches'], 6)
                self.assertIn(r['center'], centers)


if __name__ == '__main__':
    unittest.main()
