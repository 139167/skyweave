"""Record provenance and independently regrade stored classifiers without a fit."""

import json

import pytest
import torch

from skyweave.cli import main
from skyweave.evaluation import retention


def test_archive_roundtrip_and_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "EPOCHS", 2)
    path = tmp_path / "report.json"
    args = ["probe-retention", "--runs", "1", "--output", str(path)]
    initial = torch.get_rng_state()
    assert main(args) == 0
    first = path.read_bytes()
    assert main(args) == 0 and path.read_bytes() == first
    report = json.loads(first)
    assert len(report["source_sha256"]) == 3
    stages = report["trials"][0]["stages"]
    for method in retention.METHODS:
        assert stages[method]["parent_sha256"] == stages["before"]["weights_sha256"]
    assert len(list(tmp_path.glob("*.npz"))) == 4

    def no_training(*args):
        pytest.fail("Verification should never call training code")

    monkeypatch.setattr(retention, "_baseline", no_training)
    monkeypatch.setattr(retention, "_fit", no_training)
    assert main(["verify-retention", str(path)]) == 0
    assert retention.verify_archive(path) == {
        "scores_verified": True, "runs": 1, "stages": 4, "same_source": True
    }
    assert torch.equal(initial, torch.get_rng_state())
    report["source_sha256"] = {}
    path.write_text(json.dumps(report))
    assert not retention.verify_archive(path)["same_source"]
    stages["before"]["scores"]["assigned"]["both_correct"][0] = -1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="record mismatch"):
        retention.verify_archive(path)
    path.write_bytes(first)
    file = tmp_path / (stages["head_only"]["weights_sha256"] + ".npz")
    file.write_bytes(b"bad archive")
    with pytest.raises(ValueError, match="digest mismatch"):
        retention.verify_archive(path)


def test_invalid_retention_cli_does_not_write(tmp_path):
    path = tmp_path / "a" / "report.json"
    with pytest.raises(SystemExit) as exc:
        main(["probe-retention", "--runs", "0", "--output", str(path)])
    assert exc.value.code == 2 and not path.exists()


def test_receipt_audit_excludes_both_training_and_original_test(tmp_path, monkeypatch):
    from skyweave.evaluation.retention_audit import _remaining
    from skyweave.training.order_recall import PREFIX, _prefixes

    monkeypatch.setattr(retention, "EPOCHS", 1)
    path = tmp_path / "results.json"
    seed = 103300
    report = retention.train_archive(tmp_path, seed, 1)
    path.write_text(json.dumps(report))
    unused = _remaining(seed)
    all_rows = torch.cat([*_prefixes(seed), unused])
    assert len(all_rows.unique(dim=0)) == len(all_rows) == 3**PREFIX
    assert main(["audit-retention", str(path)]) == 0
    audit = json.loads((tmp_path / "receipts.json").read_text())
    assert audit["prefixes_per_run"] == len(unused)
    assert sum(audit["total_counts"].values()) == 2 * len(unused)
    assert audit["total_errors"]["before"] == audit["total_errors"]["head_only"]
    assert audit["total_counts"]["cancel"] == audit["total_counts"]["stay_assigned"]
    with pytest.raises(SystemExit):
        main(["audit-retention", str(path), "--output", str(path)])
    assert report == json.loads(path.read_text())
