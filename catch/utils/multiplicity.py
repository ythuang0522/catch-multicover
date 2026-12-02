"""Read and resolve probe multiplicity (multi-cover) requirements.

A multiplicity requirement states that each base of a target region must be
covered by at least k distinct probes. Requirements come from two sources:

  - a whole input dataset (e.g., a FASTA of resistance genes), which applies
    to every base of every sequence in that dataset;
  - a BED-like file of regions, which applies to the named sequences.

Where requirements overlap, the largest k applies. Bases without a
requirement need one probe (ordinary set cover).
"""

from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class MultiplicityRegion:
    """A region of a target sequence that requires k distinct probes."""

    __slots__ = ('seq_name', 'start', 'end', 'k', 'label')

    def __init__(self, seq_name, start, end, k, label=None):
        """
        Args:
            seq_name: name of the sequence; matched against the first
                whitespace-delimited word of FASTA headers, or the full
                header
            start: 0-based start (inclusive); None for the whole sequence
            end: end (exclusive); None for the whole sequence
            k: required number of distinct probes (int >= 1)
            label: optional label for reports (e.g., a gene or site name)
        """
        self.seq_name = seq_name
        self.start = start
        self.end = end
        self.k = k
        self.label = label

    def __repr__(self):
        return 'MultiplicityRegion(%r, %r, %r, %r, %r)' % (
            self.seq_name, self.start, self.end, self.k, self.label)


def read_multiplicity_bed(path):
    """Read a BED-like file of regions that require multi-cover.

    Columns (tab-separated):
      1. sequence name (first word of the FASTA header, or the full header)
      2. start (0-based, inclusive); '.' or '*' for the whole sequence
      3. end (exclusive); '.' or '*' for the whole sequence
      4. multiplicity k (int >= 1)
      5. (optional) label, written to reports
    Blank lines and lines beginning with '#', 'track' or 'browser' are
    skipped.

    Args:
        path: path to the file

    Returns:
        list of MultiplicityRegion
    """
    regions = []
    with open(path) as f:
        for line_num, line in enumerate(f, start=1):
            line = line.rstrip('\n').rstrip('\r')
            if (len(line.strip()) == 0 or line.startswith('#') or
                    line.startswith('track') or line.startswith('browser')):
                continue
            cols = line.split('\t')
            if len(cols) < 4:
                raise ValueError(("Line %d of %s has fewer than 4 "
                                  "tab-separated columns (name, start, end, "
                                  "multiplicity)") % (line_num, path))
            name = cols[0].strip()
            start_str, end_str = cols[1].strip(), cols[2].strip()
            whole = ('.', '*', '')
            if start_str in whole and end_str in whole:
                start, end = None, None
            elif start_str in whole or end_str in whole:
                raise ValueError(("Line %d of %s: give both start and end, "
                                  "or neither") % (line_num, path))
            else:
                try:
                    start, end = int(start_str), int(end_str)
                except ValueError:
                    raise ValueError(("Line %d of %s: start and end must be "
                                      "integers") % (line_num, path))
                if start < 0 or end <= start:
                    raise ValueError(("Line %d of %s: invalid region "
                                      "[%d, %d)") % (line_num, path, start,
                                                     end))
            try:
                k = int(cols[3].strip())
            except ValueError:
                raise ValueError(("Line %d of %s: multiplicity must be an "
                                  "integer") % (line_num, path))
            if k < 1:
                raise ValueError(("Line %d of %s: multiplicity must be >= 1")
                                 % (line_num, path))
            label = cols[4].strip() if len(cols) >= 5 and cols[4].strip() \
                else None
            regions += [MultiplicityRegion(name, start, end, k, label)]
    return regions


def resolve(genomes_grouped, headers_grouped, dataset_multiplicity=None,
            regions=None):
    """Resolve multiplicity requirements onto target genomes.

    Args:
        genomes_grouped: list [g_1, ..., g_m] of groupings, where g_i is a
            list of genome.Genome; each genome must consist of one
            sequence (as read by seq_io.read_genomes_from_fasta)
        headers_grouped: list [h_1, ..., h_m] parallel to genomes_grouped,
            where h_i[j] is the FASTA header of genome j in grouping i
        dataset_multiplicity: None, or a list of ints (one per grouping)
            giving the multiplicity of every base of every genome in
            that grouping
        regions: None, or a list of MultiplicityRegion

    Returns:
        tuple (genome_multiplicity, report_regions) where:
          - genome_multiplicity is a dict mapping genome.Genome to a list
            of (start, end, k) tuples, only for genomes with some k > 1
            (input to set_cover_filter.SetCoverFilter, 'multiplicity')
          - report_regions is a list of dicts with keys group, genome,
            seq_name, start, end, k, label, one per requirement and genome
            it applies to (input to coverage_analysis.Analyzer's
            multiplicity report)

    Raises:
        ValueError if dataset_multiplicity does not match the groupings,
        or a region names no input sequence
    """
    if len(genomes_grouped) != len(headers_grouped):
        raise ValueError("genomes_grouped and headers_grouped differ in length")
    if dataset_multiplicity is not None:
        if len(dataset_multiplicity) != len(genomes_grouped):
            raise ValueError(("Give one multiplicity per dataset (%d "
                              "datasets, %d values)") %
                             (len(genomes_grouped), len(dataset_multiplicity)))
        for k in dataset_multiplicity:
            if not isinstance(k, int) or k < 1:
                raise ValueError("Each dataset multiplicity must be an int >= 1")
    if regions is None:
        regions = []

    # Index regions by sequence name
    regions_by_name = defaultdict(list)
    for r in regions:
        regions_by_name[r.seq_name].append(r)
    names_matched = set()

    genome_multiplicity = {}
    report_regions = []
    for i, (genomes, headers) in enumerate(zip(genomes_grouped,
                                               headers_grouped)):
        if len(genomes) != len(headers):
            raise ValueError("Grouping %d: genomes and headers differ in "
                             "length" % (i + 1))
        for j, (gnm, header) in enumerate(zip(genomes, headers)):
            if gnm.divided_into_chrs():
                raise ValueError(("Multiplicity requires genomes with one "
                                  "sequence each"))
            size = gnm.size()
            first_word = header.split()[0] if header.split() else header
            spec = []

            if dataset_multiplicity is not None and dataset_multiplicity[i] > 1:
                k = dataset_multiplicity[i]
                spec += [(0, size, k)]
                report_regions += [{'group': i, 'genome': j,
                                    'seq_name': first_word, 'start': 0,
                                    'end': size, 'k': k,
                                    'label': 'dataset'}]

            matching = []
            for name in {first_word, header}:
                if name in regions_by_name:
                    names_matched.add(name)
                    matching += regions_by_name[name]
            for r in matching:
                if r.start is None:
                    start, end = 0, size
                else:
                    start, end = r.start, min(r.end, size)
                    if r.end > size:
                        logger.warning(("Region %s:%d-%d extends past the "
                                        "end of the sequence (%d nt); "
                                        "clipping it"), r.seq_name, r.start,
                                       r.end, size)
                    if start >= end:
                        logger.warning(("Region %s:%d-%d lies outside the "
                                        "sequence (%d nt); ignoring it"),
                                       r.seq_name, r.start, r.end, size)
                        continue
                spec += [(start, end, r.k)]
                report_regions += [{'group': i, 'genome': j,
                                    'seq_name': first_word, 'start': start,
                                    'end': end, 'k': r.k,
                                    'label': r.label or ''}]

            spec_gt1 = [t for t in spec if t[2] > 1]
            if spec_gt1:
                # Identical genomes in different groupings share a key;
                # combine their requirements (the largest k applies)
                genome_multiplicity.setdefault(gnm, [])
                genome_multiplicity[gnm] += spec_gt1

    unmatched = sorted(set(regions_by_name.keys()) - names_matched)
    if unmatched:
        raise ValueError(("Multiplicity regions name sequences that are not "
                          "in any input dataset: %s") %
                         ', '.join(unmatched[:10]) +
                         (' ...' if len(unmatched) > 10 else ''))

    return genome_multiplicity, report_regions
