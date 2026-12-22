# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""V2 smoke test: full pipeline on the synthetic sample data (CPU).

Flow (all subprocess, exactly as a user would run it):
  1. ensure data/sample exists (generate via scripts/make_sample_data.py if missing)
  2. primatid.data.prepare_species  (default quality filters)
  3. primatid.fewshot.train_ce      (1 epoch, k-shot 1, dummy checkpoint)
  4. primatid.eval.species_knn      (zero-shot KNN on the prepared splits)

A *dummy* (empty) checkpoint is used: the loaders are strict=False, so the
model starts from random init — the test verifies the pipeline mechanics
(exit codes, valid results.json with config echo), not accuracy.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
SAMPLE = REPO / "data" / "sample"


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    env["XFORMERS_DISABLED"] = "1"
    return env


def _run(args, cwd=REPO):
    r = subprocess.run([sys.executable] + args, cwd=cwd, env=_env(),
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, (
        f"command failed: {args}\nSTDOUT:\n{r.stdout[-2000:]}\nSTDERR:\n{r.stderr[-2000:]}")
    return r


@pytest.fixture(scope="module")
def sample_data():
    if not (SAMPLE / "flat_individual" / "individual.csv").exists():
        _run(["scripts/make_sample_data.py", "--output", "data/sample"])
    assert (SAMPLE / "species").is_dir()
    assert (SAMPLE / "flat_individual" / "individual.csv").is_file()
    return SAMPLE


@pytest.fixture(scope="module")
def prepared_species(tmp_path_factory, sample_data):
    out = tmp_path_factory.mktemp("prep")
    _run(["-m", "primatid.data.prepare_species",
          "--images-dir", str(SAMPLE / "species"),
          "--output-dir", str(out)])
    return out


def test_prepare_species(prepared_species):
    out = prepared_species
    for f in ("train.csv", "val.csv", "test.csv", "species_map.json", "stats.json"):
        assert (out / f).is_file(), f"missing {f}"
    # quality filters must keep the synthetic images (sharp by construction)
    stats = json.loads((out / "stats.json").read_text())
    kept = stats.get("quality_filter", {}).get("kept")
    assert kept and kept >= 24, f"too few images survived quality filter: {kept}"


def _dummy_checkpoint(tmp_path):
    p = tmp_path / "dummy_backbone.pth"
    torch.save({}, p)  # empty state dict — loaders are strict=False
    return p


def test_train_ce_smoke(prepared_species, tmp_path):
    out = tmp_path / "train_ce"
    _run(["-m", "primatid.fewshot.train_ce",
          "--checkpoint", str(_dummy_checkpoint(tmp_path)),
          "--dataset", str(SAMPLE / "flat_individual" / "individual.csv"),
          "--k-shot", "1", "--split", "0",
          "--epochs", "1", "--batch-size", "8",
          "--device", "cpu",
          "--output", str(out)])
    results_path = out / "individual" / "k1" / "split0" / "results.json"
    assert results_path.is_file(), f"missing {results_path}"
    r = json.loads(results_path.read_text())
    assert r.get("status") == "ok", f"unexpected status: {r.get('status')} ({r})"
    assert "config" in r and r["config"], "results.json must echo the config"
    assert r["config"].get("device") == "cpu"
    assert "macro_accuracy" in r and "micro_accuracy" in r
    assert (out / "individual" / "k1" / "split0" / "checkpoint.pth").is_file()


def test_species_knn_smoke(prepared_species, tmp_path):
    out = tmp_path / "knn"
    _run(["-m", "primatid.eval.species_knn",
          "--checkpoint", str(_dummy_checkpoint(tmp_path)),
          "--train-csv", str(prepared_species / "train.csv"),
          "--test-csv", str(prepared_species / "test.csv"),
          "--device", "cpu", "--batch-size", "64",
          "--output", str(out)])
    report_path = out / "report.json"
    assert report_path.is_file(), f"missing {report_path}"
    rep = json.loads(report_path.read_text())
    assert "config" in rep and rep["config"], "report.json must echo the config"
    assert "k10" in rep.get("species_knn", {}), "species_knn missing k10 results"
