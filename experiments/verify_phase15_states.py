"""Post-run CPU FP32 verification only. Does not replace registered CUDA metrics."""
import argparse
import json
from pathlib import Path

import torch

from .phase15_calibration import TrainingOnly, require, digest
from .phase10_training import Preprocess
from .replay_quota import build_model
from .replay_utility import split_indices


@torch.inference_mode()
def verify(data_dir, archive):
    report = json.loads((archive/'summary.json').read_text())
    require(report['complete'] and not report['smoke'], 'need completed development pilot')
    data = TrainingOnly(data_dir, train=True, download=False)
    y = torch.tensor(data.targets)
    _, held = split_indices(y.numpy(), False)
    require(report['holdout'] == digest(json.dumps(held).encode()), 'holdout changed')
    ids = torch.tensor(held).flatten()
    labels = y[ids]
    x = torch.from_numpy(data.data).permute(0, 3, 1, 2)[ids]
    pre = Preprocess(torch.device('cpu'), 0, False)
    model = build_model('resnet18', 'cifar10', 10).eval()
    result = {}
    for name, r in report['arms'].items():
        path = archive/(name+'.pt')
        require(digest(path.read_bytes()) == r['checkpoint_sha256'], 'wrong checkpoint')
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['model'])
        logits = torch.cat([model(pre(batch)) for batch in x.split(64)])
        require(torch.isfinite(logits).all(), 'nonfinite predictions')
        pred = logits.argmax(1)
        result[name] = dict(correct=int((pred == labels).sum()),
                            correct_by_pair=(pred == labels).reshape(5, 500).sum(1).tolist(),
                            predicted_counts=torch.bincount(pred, minlength=10).tolist())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(verify(args.data_dir, args.archive), indent=2))
