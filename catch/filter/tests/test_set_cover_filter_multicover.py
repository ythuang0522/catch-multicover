"""Tests for multi-cover in the set cover filter.
"""

import logging
import random
import unittest

from catch.filter import set_cover_filter as scf
from catch.filter import candidate_probes
from catch import genome


def probe_depth(probes, seq, cover_extension):
    """Number of distinct probes (exact match) whose cover contains each
    position of seq."""
    depth = [0] * len(seq)
    for p in probes:
        covered = set()
        start = seq.find(p.seq_str)
        while start != -1:
            a = max(0, start - cover_extension)
            b = min(len(seq), start + len(p.seq_str) + cover_extension)
            covered.update(range(a, b))
            start = seq.find(p.seq_str, start + 1)
        for pos in covered:
            depth[pos] += 1
    return depth


class TestSetCoverFilterMulticover(unittest.TestCase):

    def setUp(self):
        logging.disable(logging.WARNING)
        rng = random.Random(3)
        self.seqs = [''.join(rng.choice('ACGT') for _ in range(400)),
                     ''.join(rng.choice('ACGT') for _ in range(300))]
        self.genomes = [[genome.Genome.from_one_seq(s) for s in self.seqs]]
        self.probe_length, self.stride = 30, 5
        self.candidates = [[]]
        for g in self.genomes[0]:
            self.candidates[0] += candidate_probes.\
                make_candidate_probes_from_sequences(
                    g.seqs, probe_length=self.probe_length,
                    probe_stride=self.stride)

    def tearDown(self):
        logging.disable(logging.NOTSET)

    def run_filter(self, multiplicity=None, cover_extension=0):
        f = scf.SetCoverFilter(mismatches=0, lcf_thres=self.probe_length,
                               coverage=1.0, cover_extension=cover_extension,
                               kmer_probe_map_k=10,
                               multiplicity=multiplicity)
        f._force_num_processes = 1
        out = f.filter(self.candidates, self.genomes, input_is_grouped=True)
        return [p for group in out for p in group]

    def available_depth(self, seq, cover_extension):
        return probe_depth(self.candidates[0], seq, cover_extension)

    def check(self, probes, multiplicity, cover_extension):
        for g, seq in zip(self.genomes[0], self.seqs):
            got = probe_depth(probes, seq, cover_extension)
            avail = self.available_depth(seq, cover_extension)
            spec = multiplicity.get(g, [])
            for pos in range(len(seq)):
                need = 1
                for a, b, k in spec:
                    if a <= pos < b:
                        need = max(need, k)
                self.assertGreaterEqual(got[pos], min(need, avail[pos]),
                                        msg="position %d" % pos)

    def test_no_multiplicity_matches_original(self):
        a = self.run_filter()
        b = self.run_filter(multiplicity={})
        self.assertEqual(set(a), set(b))

    def test_region_multicover(self):
        g0, g1 = self.genomes[0]
        mult = {g0: [(100, 220, 4)], g1: [(0, 300, 2)]}
        base = self.run_filter()
        probes = self.run_filter(multiplicity=mult)
        self.assertGreater(len(probes), len(base))
        self.check(probes, mult, 0)
        # The base design gives 1x outside regions only
        self.assertLess(min(probe_depth(base, self.seqs[0], 0)[100:220]), 4)

    def test_region_multicover_with_extension(self):
        g0, _ = self.genomes[0]
        mult = {g0: [(50, 150, 3)]}
        probes = self.run_filter(multiplicity=mult, cover_extension=10)
        self.check(probes, mult, 10)

    def test_demand_above_available_is_capped(self):
        g0, _ = self.genomes[0]
        # Stride 5 and length 30 give at most 6 candidates per base
        mult = {g0: [(100, 200, 50)]}
        probes = self.run_filter(multiplicity=mult)
        self.check(probes, mult, 0)


if __name__ == '__main__':
    unittest.main()
