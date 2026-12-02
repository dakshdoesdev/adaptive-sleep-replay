"""Build a mounted-data Kaggle notebook for loss-geometry calibration."""
from __future__ import annotations
import base64
import gzip
import hashlib
import json
from pathlib import Path

try:
    from .build_phase10_kaggle import FILES, ROOT, code
except ImportError:
    from build_phase10_kaggle import FILES, ROOT, code

def main():
    source = ROOT/"notebooks/kaggle_phase10_training.ipynb"
    nb = json.loads(source.read_text())
    new_files = (*FILES,"experiments/phase10_balance.py")
    blobs = {f:(ROOT/f).read_bytes() for f in new_files}
    payload = {f:base64.b64encode(gzip.compress(b,mtime=0)).decode() for f,b in blobs.items()}
    hashes = {f:hashlib.sha256(b).hexdigest() for f,b in blobs.items()}
    setup = "".join(nb["cells"][1]["source"]).splitlines(True)
    for n,line in enumerate(setup):
        if line.startswith("SOURCE = "):
            setup[n] = f"SOURCE = {payload!r}\n"
        elif line.startswith("SHA256 = "):
            setup[n] = f"SHA256 = {hashes!r}\n"
    setup = "".join(setup).replace("/kaggle/working/asr-phase10","/kaggle/working/asr-phase10b")
    nb["cells"][0]["source"] = ["# Phase 10B: unmasked and class-balanced loss calibration\n",
        "Development-only global Class-IL results are primary. The task-masked score requires an oracle and is a diagnostic only. The CUDA smoke must pass before the configured matrix."]
    nb["cells"][1] = code(setup)
    nb["cells"][2] = code('''RUN_TIER2 = True
EPOCHS_PER_TASK = 6
METHODS = ["unmasked_equal_exposure", "class_balanced", "balanced_periodic",
           "balanced_random", "balanced_old_loss"]
prefix = [sys.executable, "-m", "experiments.phase10_balance", "--data-dir", DATA_DIR, "--device", "cuda",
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
        print(json.dumps({"method": a["method"], "primary_dev_class_il": a["final_class_il_accuracy"],
            "task_masked_diagnostic_only": a["final_task_masked_diagnostic"], "old": a["final_old_accuracy"],
            "last": a["final_last_task_accuracy"], "forgetting": a["mean_forgetting"],
            "skips": a["skipped_updates"]}))
''')
    out = ROOT/"notebooks/kaggle_phase10b_balance.ipynb"
    out.write_text(json.dumps(nb,indent=1)+"\n")
    print(out.name,hashlib.sha256(out.read_bytes()).hexdigest())

if __name__ == "__main__":
    main()
