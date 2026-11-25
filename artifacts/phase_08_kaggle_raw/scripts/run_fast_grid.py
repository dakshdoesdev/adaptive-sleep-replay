import os, sys, json, time, subprocess, itertools

METHODS = ['er', 'er_ace', 'derpp', 'gdumb', 'sgd', 'two_stage_pud', 'two_stage_cld', 'two_stage_joint', 'two_stage_mem']
SEEDS = list(range(42, 52))

gpu_id = sys.argv[1]
shard_id = int(sys.argv[2])
nshards = int(sys.argv[3])
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 10

pairs = list(itertools.product(METHODS, SEEDS))
my_pairs = [p for k, p in enumerate(pairs) if k % nshards == shard_id]

os.makedirs("artifacts/phase_08_checkpoints", exist_ok=True)
os.makedirs("logs", exist_ok=True)
env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_id}

print(f"[GPU {gpu_id}] Shard {shard_id}/{nshards} started: {len(my_pairs)} runs (epochs={epochs})", flush=True)

for idx, (m, s) in enumerate(my_pairs, 1):
    tag = f"{m}_s{s}"
    ckpt = f"artifacts/phase_08_checkpoints/{tag}.json"
    if os.path.exists(ckpt):
        print(f"[GPU {gpu_id}][{idx}/{len(my_pairs)}] SKIP {tag} (already completed)", flush=True)
        continue

    cmd = [
        sys.executable, "-u", "vendor/mammoth/main.py",
        "--model", m,
        "--dataset", "seq-cifar10",
        "--buffer_size", "500",
        "--n_epochs", str(epochs),
        "--batch_size", "64",
        "--code_optimization", "1",
        "--num_workers", "2",
        "--lr", "0.1",
        "--seed", str(s),
        "--base_path", "data/",
        "--non_verbose", "1"
    ]
    if m == "derpp":
        cmd.extend(["--alpha", "0.3", "--beta", "0.5"])
    elif m == "two_stage_pud":
        cmd.extend(["--trigger_type", "pud"])
    elif m == "two_stage_cld":
        cmd.extend(["--trigger_type", "cld"])

    t0 = time.time()
    log_path = f"logs/{tag}.log"
    with open(log_path, "w") as lf:
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    
    elapsed = time.time() - t0
    final_acc = None
    if rc == 0 and os.path.exists(log_path):
        for line in open(log_path, errors="replace"):
            if "Class-IL" in line and "%" in line:
                try:
                    final_acc = float(line.split("Class-IL]:")[1].split("%")[0].strip())
                except Exception:
                    pass
        print(f"[GPU {gpu_id}][{idx}/{len(my_pairs)}] OK {tag} in {elapsed:.1f}s (Acc: {final_acc}%)", flush=True)
    else:
        print(f"[GPU {gpu_id}][{idx}/{len(my_pairs)}] FAIL {tag} (exit code {rc}) in {elapsed:.1f}s", flush=True)

    with open(ckpt, "w") as f:
        json.dump({"method": m, "seed": s, "status": "COMPLETED" if rc == 0 else "FAILED", "final_acc": final_acc, "elapsed": elapsed}, f)

print(f"[GPU {gpu_id}] Shard {shard_id} complete!", flush=True)
