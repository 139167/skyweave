"""Independent unpadded replay and post-hoc precision sensitivity for 106319."""

import csv
import json
import lzma
import sys

import torch
from torch.nn.functional import one_hot

from check import HERE, PREFIXES, SEEDS, TICKS, previous, read_block
from skyweave.evaluation.retention import _digest, _load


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


def step(model, batch):
    hidden = None
    for tick, frame in enumerate(batch.unbind(1), start=513 - batch.size(1)):
        _, hidden = model.encoder(frame[:, None], hidden)
        if tick in TICKS:
            yield tick, hidden[0], model.readout(hidden[0])


@torch.no_grad()
def replay():
    root = HERE.parents[2] / "runs/validation/0036/new"
    raw = (root / "retention.json").read_bytes()
    with (HERE.parent / "0036-windows/sources.csv").open() as fp:
        sources = {int(r["seed"]): r for r in csv.DictReader(fp)
                   if r["group"] == "new" and r["stage"] == "rehearsal"}
    episodes = previous()
    batches = [sequences(s) for s in (0, 3)]
    with lzma.open(HERE / "observations.csv.xz", "rt") as fp:
        rows = csv.reader(fp)
        next(rows)
        for seed, trial in zip(SEEDS, json.loads(raw)["trials"], strict=True):
            assert seed == trial["seed"] and _digest(raw) == sources[seed]["archive_sha256"]
            digest = trial["stages"]["rehearsal"]["weights_sha256"]
            assert digest == sources[seed]["weights_sha256"]
            model = _load(root, digest)
            records = {t: read_block(rows, seed, t, episodes) for t in TICKS}
            for i, batch in enumerate(batches):
                for tick, states, logits in step(model, batch):
                    items = [x for _, p in records[tick][128*i:128*(i+1)] for x in p]
                    assert torch.equal(states, torch.tensor([x[0] for x in items])), (seed, i, tick)
                    scores = logits[:, 1].double() - logits[:, 0].double()
                    assert scores.tolist() == [x[1] for x in items], (seed, i, tick)
            if seed == 106319:
                precision(model.double(), batches, records[512])
        assert next(rows, None) is None
    print("Verified 71,680 states and score differences.", file=sys.stderr)


def precision(model, batches, final):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["spacing", "side", "prefix", "distance64", "applied_score64", "cancelled_score64"])
    for i, batch in enumerate(batches):
        tick, hidden, logits = list(step(model, batch.double()))[-1]
        assert tick == 512
        scores = (logits[:, 1] - logits[:, 0]).view(-1, 2)
        for j, (a, b) in enumerate(hidden.view(-1, 2, 16)):
            _, (applied, cancelled) = final[128*i+j]
            if applied[0] == cancelled[0]:
                writer.writerow([3*i, ("left", "right")[j//64], PREFIXES[j%64],
                                 float((a-b).norm()), *scores[j].tolist()])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    replay()
