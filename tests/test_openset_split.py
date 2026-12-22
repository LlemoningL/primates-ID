# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""V1 unit test: individual_split determinism and open-set invariants.

Pure numpy (the split itself is numpy-only; importing primatid.fewshot.losses
pulls in torch, but no GPU is used).

Contract under test (primatid.fewshot.losses.individual_split docstring):
  * same (labels, open_seed, open_frac) -> identical (known, unknown) sets
  * known/unknown are disjoint and their union is every individual
  * min_known=4 / min_unknown=2 floor semantics at the N=12 and N=3 edges
"""
import numpy as np
import pytest

from primatid.fewshot.losses import individual_split


def _labels(n_indivs, imgs_per=3, seed=7):
    raw = np.repeat(np.arange(n_indivs), imgs_per)
    rng = np.random.RandomState(seed)
    rng.shuffle(raw)
    return raw


@pytest.mark.parametrize("n_indivs", [12, 6, 3])
def test_determinism_same_seed(n_indivs):
    labels = _labels(n_indivs)
    for seed in (0, 42):
        k1, u1 = individual_split(labels, seed)
        k2, u2 = individual_split(labels, seed)
        assert k1 == k2
        assert u1 == u2


@pytest.mark.parametrize("open_frac", [0.5])
def test_determinism_custom_frac(open_frac):
    labels = _labels(12)
    k1, u1 = individual_split(labels, 3, open_frac=open_frac)
    k2, u2 = individual_split(labels, 3, open_frac=open_frac)
    assert k1 == k2
    assert u1 == u2


@pytest.mark.parametrize("n_indivs", [12, 6, 3, 5, 4])
def test_disjoint_and_full_coverage(n_indivs):
    labels = _labels(n_indivs)
    all_indivs = set(np.unique(labels).tolist())
    for seed in (0, 1, 42):
        known, unknown = individual_split(labels, seed)
        assert known.isdisjoint(unknown)
        assert known | unknown == all_indivs
        assert set(known).issubset(all_indivs)
        assert set(unknown).issubset(all_indivs)


def test_boundary_n12():
    # N=12, default open_frac=1/3: 4 unknown (frac floor met), 8 known
    labels = _labels(12)
    known, unknown = individual_split(labels, 42)
    assert len(known) == 8
    assert len(unknown) == 4


def test_boundary_n3():
    # N=3, default open_frac=1/3: unknown floor 2 applies, known floor 4
    # cannot be met -> 1 known / 2 unknown
    labels = _labels(3)
    known, unknown = individual_split(labels, 42)
    assert len(known) == 1
    assert len(unknown) == 2


def test_boundary_n6_exact_min_known():
    # N=6: 2 unknown (= round(6/3)), known lands exactly on min_known=4
    labels = _labels(6)
    known, unknown = individual_split(labels, 42)
    assert len(known) == 4
    assert len(unknown) == 2


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
