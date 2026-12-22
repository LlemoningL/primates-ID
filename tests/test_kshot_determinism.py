# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""V1 unit test: kshot_split determinism and invariants (pure numpy, no GPU).

Contract under test (see primatid.common.splits.kshot_split docstring):
  * same (labels, k, seed[, n_gallery_indivs]) -> bit-identical masks
  * individuals with a single image never enter the gallery
  * individuals with no gallery image are excluded from the query side
  * masks are mutually exclusive (an image is never both gallery and query)
"""
import numpy as np
import pytest

from primatid.common.splits import kshot_split

# 14 individuals with image counts spanning degenerate and large cases,
# including one single-image individual (counts[0] == 1).
COUNTS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30]


def _labels(seed=1234):
    """Non-contiguous label array (shuffled), fixed by seed."""
    raw = np.repeat(np.arange(len(COUNTS)), COUNTS)
    rng = np.random.RandomState(seed)
    rng.shuffle(raw)
    return raw


def _per_label_counts(labels):
    counts = {}
    for lbl in np.unique(labels):
        counts[int(lbl)] = int((labels == lbl).sum())
    return counts


LABELS = _labels()
N_INDIVS = len(COUNTS)
COUNTS_BY_LBL = _per_label_counts(LABELS)


# ── determinism ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("k", [1, 2, 5, -1])
@pytest.mark.parametrize("seed", [0, 7, 42])
def test_determinism_closed_set(k, seed):
    g1, q1 = kshot_split(LABELS, k, seed)
    g2, q2 = kshot_split(LABELS, k, seed)
    assert np.array_equal(g1, g2)
    assert np.array_equal(q1, q2)


@pytest.mark.parametrize("n_gallery_indivs", [0, 1, 3, 7, N_INDIVS, N_INDIVS + 6])
@pytest.mark.parametrize("k", [5, -1])
def test_determinism_open_set(n_gallery_indivs, k):
    g1, q1 = kshot_split(LABELS, k, seed=42, n_gallery_indivs=n_gallery_indivs)
    g2, q2 = kshot_split(LABELS, k, seed=42, n_gallery_indivs=n_gallery_indivs)
    assert np.array_equal(g1, g2)
    assert np.array_equal(q1, q2)


# ── invariants, closed-set (n_gallery_indivs=None) ─────────────────────────

@pytest.mark.parametrize("k", [1, 2, 5, -1])
def test_single_image_individual_never_in_gallery(k):
    g, _ = kshot_split(LABELS, k, seed=11)
    for lbl, n in COUNTS_BY_LBL.items():
        idx = np.where(LABELS == lbl)[0]
        if n == 1:
            assert g[idx].sum() == 0, "single-image individual entered gallery"


@pytest.mark.parametrize("k", [1, 2, 5, -1])
def test_closed_set_invariants(k):
    g, q = kshot_split(LABELS, k, seed=11)
    # mutual exclusivity
    assert not np.any(g & q)
    # no-gallery individual is excluded from query as well
    for lbl, n in COUNTS_BY_LBL.items():
        idx = np.where(LABELS == lbl)[0]
        if g[idx].sum() == 0:
            assert q[idx].sum() == 0
        else:
            # every gallery individual keeps >= 1 query image
            assert q[idx].sum() >= 1
            expected = max(1, n // 2) if k == -1 else min(k, n - 1)
            assert g[idx].sum() == expected
    # union covers exactly the multi-image individuals
    for i in range(len(LABELS)):
        n = COUNTS_BY_LBL[int(LABELS[i])]
        assert bool(g[i] or q[i]) == (n >= 2)


def test_k_minus_one_is_50_50():
    g, q = kshot_split(LABELS, -1, seed=3)
    for lbl, n in COUNTS_BY_LBL.items():
        idx = np.where(LABELS == lbl)[0]
        if n >= 2:
            assert g[idx].sum() == max(1, n // 2)
            assert q[idx].sum() == n - max(1, n // 2) >= 1


# ── invariants, open-set (n_gallery_indivs) ────────────────────────────────

@pytest.mark.parametrize("n_gallery_indivs", [0, 1, 3, 7])
@pytest.mark.parametrize("k", [5, -1])
def test_open_set_invariants(n_gallery_indivs, k):
    g, q = kshot_split(LABELS, k, seed=9, n_gallery_indivs=n_gallery_indivs)
    # mutual exclusivity
    assert not np.any(g & q)
    n_with_gallery = 0
    n_query_only = 0
    for lbl, n in COUNTS_BY_LBL.items():
        idx = np.where(LABELS == lbl)[0]
        if n == 1:
            # single-image individual: never gallery; excluded from query
            # only when selected, else stays query-only
            assert g[idx].sum() == 0
            if q[idx].sum() not in (0, n):
                raise AssertionError("partial query mask")
        if g[idx].sum() > 0:
            n_with_gallery += 1
            # demotion invariant: gallery individuals keep >= 1 query image
            assert q[idx].sum() >= 1
        elif q[idx].sum() == n:
            n_query_only += 1
    # at most n_gallery_indivs individuals can form the gallery
    assert n_with_gallery <= n_gallery_indivs
    # unselected individuals remain in query as the unknown set
    assert n_query_only >= N_INDIVS - n_gallery_indivs
    if n_gallery_indivs == 0:
        assert g.sum() == 0
        assert q.sum() == len(LABELS)


def test_open_set_full_coverage_at_and_above_n():
    # N >= n_indivs: every multi-image individual must have a gallery image
    for n_gallery_indivs in (N_INDIVS, N_INDIVS + 3):
        g, q = kshot_split(LABELS, 5, seed=5, n_gallery_indivs=n_gallery_indivs)
        for lbl, n in COUNTS_BY_LBL.items():
            idx = np.where(LABELS == lbl)[0]
            if n >= 2:
                assert g[idx].sum() > 0
                assert q[idx].sum() >= 1
            else:
                assert g[idx].sum() == 0
                assert q[idx].sum() == 0
        assert not np.any(g & q)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
