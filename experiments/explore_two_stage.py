import time
import numpy as np
import torch
import torch.nn.functional as F
from compare_two_stage_consolidation import build_model, get_split_loaders, ReservoirBuffer, final_layer_grad_cosine, evaluate_tasks, compute_metrics, set_seed

device = torch.device('cuda')

def eval_config(
    gate_interval=10,
    probe_delta=0.05,
    grad_conflict_thresh=0.0,
    max_burst_steps=8,
    relative_probe=True, # compare to task baseline rather than leaky EMA
    include_current_in_burst=False, # mix current batch into burst to prevent reciprocal forgetting
    epochs=3,
    seed=42
):
    set_seed(seed)
    train_loaders, test_loaders, num_classes, cpt = get_split_loaders('mnist', './data', 128, 5, seed)
    model = build_model('mlp', 'mnist', num_classes).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    buf = ReservoirBuffer(500, device)

    T = len(train_loaders)
    acc_mat = np.zeros((T, T), dtype=np.float64)

    replay_used = trigger_checks = sleep_bursts = 0
    step = 0
    t0 = time.perf_counter()

    for tid, loader in enumerate(train_loaders):
        model.train()
        task_base_probe_loss = None
        probe_ema = None

        for _ep in range(epochs):
            for x, y in loader:
                step += 1
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()

                out = model(x)
                loss = F.cross_entropy(out, y)
                loss.backward()
                optimizer.step()
                buf.add(x, y)

                if len(buf) >= 32 and step % gate_interval == 0 and tid > 0:
                    trigger_checks += 1
                    mx, my, _ = buf.sample(32)

                    with torch.no_grad():
                        p_loss = F.cross_entropy(model(mx), my).item()

                    if relative_probe:
                        if task_base_probe_loss is None:
                            task_base_probe_loss = p_loss
                        spike = (p_loss - task_base_probe_loss) > probe_delta
                    else:
                        if probe_ema is None:
                            probe_ema = p_loss
                        spike = (p_loss - probe_ema) > probe_delta
                        probe_ema = 0.9 * probe_ema + 0.1 * p_loss

                    do_sleep = False
                    if spike:
                        model.zero_grad()
                        la = F.cross_entropy(model(x), y)
                        lb = F.cross_entropy(model(mx), my)
                        cos = final_layer_grad_cosine(model, la, lb)
                        model.zero_grad()
                        if cos < -grad_conflict_thresh:
                            do_sleep = True

                    if do_sleep:
                        sleep_bursts += 1
                        prev_bl = None
                        for _b in range(max_burst_steps):
                            bx, by, _ = buf.sample(32)
                            optimizer.zero_grad()
                            if include_current_in_burst:
                                cx = torch.cat([x[:min(len(x), len(bx))], bx])
                                cy = torch.cat([y[:min(len(y), len(by))], by])
                                bl = F.cross_entropy(model(cx), cy)
                            else:
                                bl = F.cross_entropy(model(bx), by)
                            bl.backward()
                            optimizer.step()
                            replay_used += bx.size(0)
                            cur = bl.item()
                            if prev_bl is not None and abs(prev_bl - cur) < 0.01:
                                break
                            prev_bl = cur

                        # After sleep, reset the baseline probe loss
                        with torch.no_grad():
                            task_base_probe_loss = F.cross_entropy(model(mx), my).item()
                            probe_ema = task_base_probe_loss

        acc_mat[tid] = evaluate_tasks(model, test_loaders, device)

    wall = time.perf_counter() - t0
    m = compute_metrics(acc_mat)
    m.update({
        'replay_used': replay_used,
        'sleep_bursts': sleep_bursts,
        'trigger_checks': trigger_checks,
        'wall_s': wall
    })
    return m

# Quick parameter search
configs = [
    # Baseline checks
    {'desc': 'Default params (leaky EMA, no current)', 'relative_probe': False, 'probe_delta': 0.15, 'grad_conflict_thresh': 0.05, 'gate_interval': 20, 'max_burst_steps': 4, 'include_current_in_burst': False},
    # More frequent checks, lower delta
    {'desc': 'gi=10, delta=0.05, grad=0.0, max_burst=8', 'relative_probe': False, 'probe_delta': 0.05, 'grad_conflict_thresh': 0.0, 'gate_interval': 10, 'max_burst_steps': 8, 'include_current_in_burst': False},
    # Relative probe to task baseline
    {'desc': 'Relative probe, gi=10, delta=0.10, grad=0.0, max_burst=8', 'relative_probe': True, 'probe_delta': 0.10, 'grad_conflict_thresh': 0.0, 'gate_interval': 10, 'max_burst_steps': 8, 'include_current_in_burst': False},
    # Relative probe with joint burst (prevent reciprocal forgetting)
    {'desc': 'Relative probe + Joint burst, gi=10, delta=0.10, grad=0.0, max_burst=8', 'relative_probe': True, 'probe_delta': 0.10, 'grad_conflict_thresh': 0.0, 'gate_interval': 10, 'max_burst_steps': 8, 'include_current_in_burst': True},
    # Higher burst count
    {'desc': 'Relative probe + Joint burst, gi=10, delta=0.05, grad=-0.05, max_burst=12', 'relative_probe': True, 'probe_delta': 0.05, 'grad_conflict_thresh': -0.05, 'gate_interval': 10, 'max_burst_steps': 12, 'include_current_in_burst': True},
    # Very active consolidation
    {'desc': 'Active consolidation: gi=5, delta=0.05, grad=0.05, max_burst=6, joint', 'relative_probe': True, 'probe_delta': 0.05, 'grad_conflict_thresh': 0.05, 'gate_interval': 5, 'max_burst_steps': 6, 'include_current_in_burst': True},
]

print(f"{'Config Description':55s} | {'Acc':>7s} | {'Fgt':>7s} | {'Replay':>7s} | {'Bursts':>6s} | {'Time':>6s}")
print('-' * 100)
for c in configs:
    desc = c.pop('desc')
    res = eval_config(**c)
    print(f"{desc:55s} | {res['final_average_accuracy']*100:6.2f}% | {res['average_forgetting']*100:6.2f}p | {res['replay_used']:7d} | {res['sleep_bursts']:6d} | {res['wall_s']:5.1f}s")
