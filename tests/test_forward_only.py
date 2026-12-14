import numpy
import pytest

from modiscolite import affinitymat
from modiscolite import aggregator
from modiscolite import util
from modiscolite.core import Seqlet
from modiscolite.core import TrackSet
from modiscolite.tfmodisco import TFMoDISco


@pytest.fixture
def strands():
	rng = numpy.random.default_rng(42)
	motif = numpy.eye(4)[rng.integers(4, size=28)]
	data = numpy.stack([motif, motif[::-1, ::-1], motif])
	tracks = TrackSet(data, data, data)
	return tracks.create_seqlets([Seqlet(i, 0, 28, False) for i in range(3)])


def test_forward_only_affinities(strands):
	# Identical forward copies still match. The reverse complement matches
	# perfectly only with the default two-strand comparison.
	for kwargs in ({}, dict(reverse_complement=True), dict(reverse_complement=False)):
		coarse, neighbors = affinitymat.cosine_similarity_from_seqlets(
			strands, n_neighbors=2, sign=1, **kwargs)
		fine = affinitymat.jaccard_from_seqlets(strands, min_overlap=0.7,
			seqlet_neighbors=neighbors, **kwargs)

		for scores in (coarse, fine):
			row = scores[0, numpy.argsort(neighbors[0])]
			numpy.testing.assert_allclose(row[[0, 2]], 1, atol=1e-6)
			if kwargs.get('reverse_complement', True):
				assert row[1] == pytest.approx(1, abs=1e-6)
			else:
				assert row[1] < 0.9


@pytest.mark.parametrize('metric', [affinitymat.jaccard, affinitymat.pearson_correlation])
def test_forward_only_alignment(strands, metric):
	fwd, rev = util.get_2d_data_from_patterns(strands)
	args = fwd[:1], fwd[1:2], rev[1:2], metric, 0.7
	assert aggregator._best_alignment(*args)[1]
	offset, rc, score = aggregator._best_alignment(*args, reverse_complement=False)
	assert not rc
	numpy.testing.assert_allclose([score, offset],
		metric(fwd[1:2], fwd[:1], 0.7).squeeze())


def test_forward_only_discovery():
	# The two halves carry opposite orientations of an asymmetric motif.
	rng = numpy.random.default_rng(69)
	one_hot = numpy.eye(4)[rng.integers(4, size=(320, 100))]
	hypothetical = rng.normal(0, 0.06, one_hot.shape)
	motif = numpy.eye(4)[[0, 2, 1, 3, 0, 1, 0, 1, 3, 3, 2, 2, 0, 1]]
	for i, pattern in enumerate((motif, motif[::-1, ::-1])):
		rows = slice(i*160, (i+1)*160)
		one_hot[rows, 43:57] = pattern
		hypothetical[rows, 43:57] += 3*pattern

	pos, _ = TFMoDISco(one_hot, hypothetical, sliding_window_size=12,
		flank_size=8, trim_to_window_size=14, initial_flank_to_add=4,
		final_min_cluster_size=20, n_leiden_runs=3,
		nearest_neighbors_to_compute=100, reverse_complement=False)

	assert pos
	assert not any(s.is_revcomp for pattern in pos for s in pattern.seqlets)
	fractions = [numpy.mean([s.example_idx < 160 for s in pattern.seqlets])
		for pattern in pos]
	assert min(fractions) < 0.05
	assert max(fractions) > 0.95
