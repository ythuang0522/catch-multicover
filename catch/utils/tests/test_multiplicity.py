"""Tests for the multiplicity module.
"""

import logging
import os
import tempfile
import unittest

from catch import genome
from catch.utils import multiplicity


class TestMultiplicity(unittest.TestCase):

    def setUp(self):
        logging.disable(logging.WARNING)

    def tearDown(self):
        logging.disable(logging.NOTSET)

    def write(self, text):
        f = tempfile.NamedTemporaryFile('w', suffix='.bed', delete=False)
        f.write(text)
        f.close()
        self.addCleanup(os.remove, f.name)
        return f.name

    def test_read_bed(self):
        path = self.write("# comment\n"
                          "seqA\t10\t20\t4\trpoB_S450\n"
                          "seqB\t.\t.\t2\n"
                          "\n")
        regions = multiplicity.read_multiplicity_bed(path)
        self.assertEqual(len(regions), 2)
        self.assertEqual((regions[0].seq_name, regions[0].start,
                          regions[0].end, regions[0].k, regions[0].label),
                         ('seqA', 10, 20, 4, 'rpoB_S450'))
        self.assertEqual((regions[1].start, regions[1].end, regions[1].k),
                         (None, None, 2))

    def test_read_bed_errors(self):
        for text in ["seqA\t10\t20\n", "seqA\t20\t10\t2\n",
                     "seqA\t10\t20\t0\n", "seqA\t10\t.\t2\n",
                     "seqA\tx\t20\t2\n"]:
            with self.assertRaises(ValueError):
                multiplicity.read_multiplicity_bed(self.write(text))

    def test_resolve(self):
        g1 = genome.Genome.from_one_seq('A' * 100)
        g2 = genome.Genome.from_one_seq('C' * 50)
        g3 = genome.Genome.from_one_seq('G' * 30)
        genomes = [[g1, g2], [g3]]
        headers = [['chr1 desc', 'chr2'], ['gene3']]
        regions = [multiplicity.MultiplicityRegion('chr1', 10, 20, 4, 'site'),
                   multiplicity.MultiplicityRegion('chr2', 40, 80, 3),
                   multiplicity.MultiplicityRegion('chr1 desc', None, None, 2)]
        gm, report = multiplicity.resolve(genomes, headers,
                                          dataset_multiplicity=[1, 2],
                                          regions=regions)
        self.assertEqual(sorted(gm[g1]), [(0, 100, 2), (10, 20, 4)])
        self.assertEqual(gm[g2], [(40, 50, 3)])
        self.assertEqual(gm[g3], [(0, 30, 2)])
        self.assertEqual(len(report), 4)

    def test_resolve_unmatched_name(self):
        g1 = genome.Genome.from_one_seq('A' * 100)
        with self.assertRaises(ValueError):
            multiplicity.resolve(
                [[g1]], [['chr1']],
                regions=[multiplicity.MultiplicityRegion('chrX', 0, 5, 2)])

    def test_resolve_dataset_count_mismatch(self):
        g1 = genome.Genome.from_one_seq('A' * 100)
        with self.assertRaises(ValueError):
            multiplicity.resolve([[g1]], [['chr1']],
                                 dataset_multiplicity=[1, 2])


if __name__ == '__main__':
    unittest.main()
