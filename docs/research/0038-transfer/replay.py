"""Replay unpadded sequences step by step, independently of the production exam."""

import csv
import hashlib
import json
import lzma

import torch
from torch.nn.functional import one_hot

from check import HERE, PREFIXES, SEEDS, TICKS, read_block
from skyweave.evaluation.retention import _load


def sequences(spacing):
    batch = []
    for lead, gap in ((137, 0), (9, 128)):
        for prefix in PREFIXES:
            events = [0] * lead + [int(prefix[0])]
            for symbol in prefix[1:]:
                events.extend([0] * spacing + [int(symbol)])
            for last in (1, 2):
                batch.append(events + [0] * gap + [last] + [0] * 512)
    return one_hot(torch.tensor(batch), 3).float()


@torch.no_grad()
def replay():
    root = HERE.parents[2] / "runs/validation/0038"
    manifest = json.loads((HERE / "manifest.json").read_text())
    raw = (root / "retention.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["archive_sha256"]
    batches = [sequences(s) for s in (0, 3)]
    with lzma.open(HERE / "observations.csv.xz", "rt") as fp:
        rows = csv.reader(fp)
        next(rows)
        for seed, trial, source in zip(SEEDS, manifest["trials"], json.loads(raw)["trials"], strict=True):
            assert seed == trial["seed"] == source["seed"]
            digests = {k: v["weights_sha256"] for k, v in source["stages"].items()}
            assert digests == trial["weights_sha256"]
            for digest in digests.values():
                assert hashlib.sha256((root / f"{digest}.npz").read_bytes()).hexdigest() == digest
            model = _load(root, digests["rehearsal"])
            records = {t: read_block(rows, seed, t) for t in TICKS}
            for i, batch in enumerate(batches):
                hidden = None
                for t, frame in enumerate(batch.unbind(1), start=513 - batch.size(1)):
                    _, hidden = model.encoder(frame[:, None], hidden)
                    if t in records:
                        items = [x for _, p in records[t][128*i:128*(i+1)] for x in p]
                        assert torch.equal(hidden[0], torch.tensor([x[0] for x in items])), (seed, i, t)
                        logits = model.readout(hidden[0]).double()
                        assert (logits[:, 1] - logits[:, 0]).tolist() == [x[1] for x in items]
        assert next(rows, None) is None
    print("Verified 80 weight digests, 71,680 states and score differences.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    replay()
