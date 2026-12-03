"""CPU-only paired final-checkpoint calibration on exported ten-way logits."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

N_CLASSES = 10
NEW = 8


def load_rows(path):
    with path.open() as source:
        rows = [(row["id"], row["label"], tuple(row["logits"]))
                for row in map(json.loads, (line for line in source if line.strip()))]
    return rows


def validate(rows):
    ids = set()
    for record, y, logits in rows:
        if not isinstance(record, str) or not record or record in ids:
            raise ValueError("unique nonempty canonical example IDs are required")
        if type(y) is not int or not 0 <= y < N_CLASSES:
            raise ValueError("invalid class label")
        if len(logits) != N_CLASSES or not all(math.isfinite(z) for z in logits):
            raise ValueError("expected ten finite logits")
        ids.add(record)
    counts = Counter(y for _, y, _ in rows)
    if set(counts) != set(range(N_CLASSES)):
        raise ValueError("each fold must contain every class")
    return ids, counts


def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


def fit_offset(rows):
    _, counts = validate(rows)
    stats = [(logsumexp(z[NEW:]) - logsumexp(z[:NEW]), y >= NEW,
              1/(N_CLASSES*counts[y])) for _, y, z in rows]

    def derivative(delta):
        return sum(w*(sigmoid(m + delta) - y) for m, y, w in stats) + .02*delta

    lo, hi = -4., 4.
    if derivative(lo) >= 0:
        return lo
    if derivative(hi) <= 0:
        return hi
    for _ in range(48):
        mid = (lo + hi)/2
        if derivative(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi)/2


def assess(rows, delta):
    _, counts = validate(rows)
    correct, old_to_new, new_to_old = Counter(), 0, 0
    for _, y, z in rows:
        # Same transform for every example; labels are only used for scoring.
        p = max(range(N_CLASSES), key=lambda k: z[k] + (delta if k >= NEW else 0))
        correct[y] += p == y
        old_to_new += y < NEW <= p
        new_to_old += p < NEW <= y
    class_acc = [correct[k]/counts[k] for k in range(N_CLASSES)]
    return {"class_il": sum(correct.values())/len(rows),
            "old": sum(class_acc[:NEW])/NEW, "new": sum(class_acc[NEW:])/(N_CLASSES-NEW),
            "old_to_new": old_to_new/sum(counts[k] for k in range(NEW)),
            "new_to_old": new_to_old/sum(counts[k] for k in range(NEW,N_CLASSES)),
            "per_class": class_acc}


def compare(cal, dev):
    cal_ids, _ = validate(cal)
    dev_ids, _ = validate(dev)
    if cal_ids & dev_ids:
        raise ValueError("calibration and evaluation IDs overlap")
    delta = fit_offset(cal)
    return {"new_logit_offset": delta, "calibration_examples": len(cal),
            "evaluation_examples": len(dev), "raw": assess(dev, 0),
            "corrected": assess(dev, delta)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cal", required=True, type=Path)
    p.add_argument("--dev", required=True, type=Path)
    args = p.parse_args()
    print(json.dumps(compare(load_rows(args.cal), load_rows(args.dev)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
