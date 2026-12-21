"""Post-hoc 0036 check: step through every new rehearsal sequence without padding."""

import json
from pathlib import Path

import torch
from torch.nn.functional import one_hot

from check import HERE, HISTORIES, SIDES, expand, read
from skyweave.evaluation.retention import _load


@torch.no_grad()
def replay():
    root = HERE.parents[2] / "runs/validation/0036/new"
    archive = json.loads((root / "retention.json").read_bytes())
    _, records = read(HERE / "episodes.csv", 5)
    _, sources = read(HERE / "sources.csv", 3)
    assert [t["seed"] for t in archive["trials"]] == list(range(106300, 106320))
    messages = torch.tensor([[int(x) for x in h] for h in HISTORIES])
    expected = messages[:, -1].eq(1).repeat(2)
    checked = 0
    for trial in archive["trials"]:
        key = ("new", str(trial["seed"]), "rehearsal")
        digest = trial["stages"]["rehearsal"]["weights_sha256"]
        assert digest == sources[key][0]
        model = _load(root, digest)
        for spacing in (0, 3):
            sequences, reference = [], []
            for side, lead, gap in [("left", 137, 0), ("right", 9, 128)]:
                for history in messages.tolist():
                    row = [0] * lead + [history[0]]
                    for symbol in history[1:6]:
                        row.extend([0] * spacing + [symbol])
                    sequences.append(row + [0] * gap + [history[-1]] + [0] * 512)
                reference.extend(list(expand(cell)) for cell in records[*key, side, str(spacing)])
            hidden = None
            errors = []
            for event in torch.tensor(sequences).unbind(1):
                feature, hidden = model.encoder(one_hot(event, 3).float()[:, None], hidden)
                errors.append(model.readout(feature[:, 0]).argmax(1) != expected)
            wrong = torch.stack(errors[-513:], 1)
            assert torch.equal(wrong, torch.tensor(reference, dtype=torch.bool)), (key, spacing)
            checked += len(wrong)
            if wrong.any():
                for side, block in zip(SIDES, wrong.chunk(2)):
                    print(trial["seed"], spacing, side, "final errors by last symbol",
                          [int(block[messages[:, -1] == s, -1].sum()) for s in (1, 2)])
    print("Verified", checked, "sequences at 513 ticks each.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    replay()
