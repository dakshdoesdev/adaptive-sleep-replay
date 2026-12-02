"""Build a reproducible, mounted-CIFAR, GPU-only Phase 10 notebook."""
from __future__ import annotations
import base64
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = tuple(f"experiments/{name}.py" for name in
              ("phase10_training","replay_utility","replay_quota","forgetting_prediction",
               "compare_two_stage_consolidation"))

def code(text):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],
            "source":text.splitlines(True)}

def main():
    raw = {f:(ROOT/f).read_bytes() for f in FILES}
    payload = {f:base64.b64encode(gzip.compress(b,mtime=0)).decode() for f,b in raw.items()}
    hashes = {f:hashlib.sha256(b).hexdigest() for f,b in raw.items()}
    cells = [{"cell_type":"markdown","metadata":{},"source":[
              "# Phase 10: strong training calibration\n",
              "Development holdout only. Attach the canonical CIFAR-10 Python dataset (unpacked `cifar-10-batches-py`) and activate Kaggle GPU. GPU smoke gates the configured matrix. Keep the notebook private when user data or in-progress work is present.\n"]},
             code(f'''import base64, gzip, hashlib, json, pathlib, subprocess, sys
import torch, torchvision

ROOT = pathlib.Path("/kaggle/working/asr-phase10")
ROOT.mkdir(parents=True, exist_ok=True)
SOURCE = {payload!r}
SHA256 = {hashes!r}
for name, encoded in SOURCE.items():
    value = gzip.decompress(base64.b64decode(encoded))
    assert hashlib.sha256(value).hexdigest() == SHA256[name], name
    target = ROOT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(value)
assert torch.cuda.is_available(), "Select a Kaggle GPU; no CPU fallback"
print(torch.cuda.get_device_name(), torch.__version__, torchvision.__version__, SHA256)

# If multiple CIFAR-10 versions are mounted, enter their exact data parent here.
DATA_DIR = None
if DATA_DIR is None:
    candidates = [p.parent for p in pathlib.Path("/kaggle/input").rglob("cifar-10-batches-py")
                  if (p / "data_batch_1").is_file()]
    assert len(candidates) == 1, f"Attach exactly one canonical unpacked CIFAR-10 data source or set DATA_DIR: {{candidates}}"
    DATA_DIR = str(candidates[0])
from torchvision.datasets import CIFAR10
canonical = CIFAR10(DATA_DIR, train=True, download=False)
assert len(canonical) == 50000
del canonical
print("Canonical CIFAR-10 integrity check passed")
'''), code('''RUN_TIER2 = True
EPOCHS_PER_TASK = 6
METHODS = ["joint", "er_ace", "periodic", "random", "old_loss"]
prefix = [sys.executable, "-m", "experiments.phase10_training", "--data-dir", DATA_DIR, "--device", "cuda",
          "--seed", "42", "--buffer-size", "500", "--match-probe"]
smoke = ROOT / "smoke"
subprocess.run(prefix + ["--out", str(smoke), "--tasks", "2", "--epochs", "1", "--steps-per-epoch", "8",
   "--batch-size", "16", "--replay-per-wake", "4", "--holdout-limit", "12",
   "--methods", *METHODS], cwd=ROOT, check=True)
result = json.loads((smoke / "summary.json").read_text())
assert result["complete"] and not any(v is False for v in result["budget_checks"].values())
if RUN_TIER2:
    out = ROOT / "tier2_m500"
    subprocess.run(prefix + ["--out", str(out), "--epochs", str(EPOCHS_PER_TASK),
       "--batch-size", "128", "--replay-per-wake", "32", "--methods", *METHODS], cwd=ROOT, check=True)
    result = json.loads((out / "summary.json").read_text())
    assert result["complete"] and not any(v is False for v in result["budget_checks"].values())
    for a in result["arms"]:
        print(a["method"], "dev class-IL", round(a["final_class_il_accuracy"]*100, 2),
              "old", round(a["final_old_accuracy"]*100, 2),
              "last", round(a["final_last_task_accuracy"]*100, 2),
              "forgetting", a["mean_forgetting"], "skips", a["skipped_updates"])
''')]
    target = ROOT/"notebooks"/"kaggle_phase10_training.ipynb"
    target.write_text(json.dumps({"cells":cells,"metadata":{"kernelspec":{
      "display_name":"Python 3","language":"python","name":"python3"}},
      "nbformat":4,"nbformat_minor":4},indent=1)+"\n")
    print(target.name,hashlib.sha256(target.read_bytes()).hexdigest())
if __name__ == "__main__":
    main()
