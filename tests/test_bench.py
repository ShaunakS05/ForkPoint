from argparse import Namespace

import pytest

import bench
import smoke
from policy import load_rules


def test_failed_evaluation_keeps_previous_results(tmp_path, monkeypatch):
    policy = tmp_path / "policy.json"
    summary = tmp_path / "heldout.csv"
    policy.write_text("previous policy", encoding="utf-8")
    summary.write_text("previous results", encoding="utf-8")

    def worker(shape, activation, method, rules_path, warmup, repeats):
        if rules_path is not None:
            assert load_rules(rules_path)[activation].small == "store"
            raise RuntimeError("worker interrupted")
        return {
            "B": shape[0], "T": shape[1], "C": shape[2], "activation": activation,
            "method": method, "path": method, "median_us": 1.0 if method == "store" else 2.0,
        }

    monkeypatch.setattr(smoke, "cuda_environment", lambda: {})
    monkeypatch.setattr(bench, "worker_result", worker)
    args = Namespace(output_dir=tmp_path, quick=True, warmup=1, repeats=1, calibrate_only=False)
    with pytest.raises(RuntimeError, match="worker interrupted"):
        bench.benchmark(args)
    assert policy.read_text(encoding="utf-8") == "previous policy"
    assert summary.read_text(encoding="utf-8") == "previous results"
    assert not (tmp_path / "calibration.csv").exists()


def test_locked_destination_rolls_back_report(tmp_path, monkeypatch):
    def write_report(args, staging):
        for filename in ("calibration.csv", "policy.json", "timings.csv"):
            (staging / filename).write_text("new", encoding="utf-8")

    monkeypatch.setattr(bench, "_run_sweep", write_report)
    policy = tmp_path / "policy.json"
    policy.write_text("previous", encoding="utf-8")
    # A directory at the last filename prevents the final replacement on all platforms.
    (tmp_path / "timings.csv").mkdir()
    args = Namespace(output_dir=tmp_path, calibrate_only=False)
    with pytest.raises(OSError):
        bench.benchmark(args)
    assert policy.read_text(encoding="utf-8") == "previous"
    assert not (tmp_path / "calibration.csv").exists()
    assert not (tmp_path / ".sweep-backup").exists()


def test_calibration_only_protects_heldout_results(tmp_path):
    (tmp_path / "heldout.csv").touch()
    with pytest.raises(ValueError, match="--output-dir"):
        bench.benchmark(Namespace(output_dir=tmp_path, calibrate_only=True))
