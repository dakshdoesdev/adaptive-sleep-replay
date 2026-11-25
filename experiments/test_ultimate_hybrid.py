import time
import numpy as np
import torch
import torch.nn.functional as F
from compare_two_stage_consolidation import build_model, get_split_loaders, ReservoirBuffer, final_layer_grad_cosine, evaluate_tasks, compute_metrics, set_seed

device = torch.device('cuda')

def eval_ultimate_hybrid(seed=42, epochs=3, gate_interval=10, probe_delta=0.05, max_burst_steps=8):
    """Two-Stage Gated Distillation with Asymmetric Masking (TS-GD)."""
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

        for _ep in range(epochs):
            for x, y in loader:
                step += 1
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()

                # --- Wake Step: ER-ACE Asymmetric Masking ---
                logits_new = model(x)
                mask = torch.full_like(logits_new, float('-inf'))
                mask[:, tid*cpt:(tid+1)*cpt] = 0.0
                loss_wake = F.cross_entropy(logits_new + mask, y)
                loss_wake.backward()
                optimizer.step()

                # Add to buffer with logit snapshot for DER++
                buf.add(x, y, logits_new.detach())

                # --- Stage 1 & 2 Gated Consolidation Check ---
                if len(buf) >= 32 and step % gate_interval == 0 and tid > 0:
                    trigger_checks += 1
                    mx, my, ml = buf.sample(32)

                    with torch.no_grad():
                        # Evaluate probe loss over all seen classes so far
                        p_loss = F.cross_entropy(model(mx), my).item()

                    if task_base_probe_loss is None:
                        task_base_probe_loss = p_loss

                    spike = (p_loss - task_base_probe_loss) > probe_delta
                    do_sleep = False
                    if spike:
                        model.zero_grad()
                        la = F.cross_entropy(model(x), y)
                        lb = F.cross_entropy(model(mx), my)
                        cos = final_layer_grad_cosine(model, la, lb)
                        model.zero_grad()
                        if cos < 0.05:
                            do_sleep = True

                    if do_sleep:
                        sleep_bursts += 1
                        # Reset momentum to clear wake inertia
                        for group in optimizer.param_groups:
                            for p in group['params']:
                                if p in optimizer.state and 'momentum_buffer' in optimizer.state[p]:
                                    optimizer.state[p]['momentum_buffer'].zero_()

                        prev_bl = None
                        for _b in range(max_burst_steps):
                            bx, by, bl_logits = buf.sample(32)
                            optimizer.zero_grad()

                            # Joint consolidation: current trace + memory buffer
                            out_curr = model(x)
                            out_mem = model(bx)
                            
                            # Full unmasked CE on both
                            l_curr = F.cross_entropy(out_curr, y)
                            l_mem = F.cross_entropy(out_mem, by)
                            
                            # DER++ logit distillation
                            l_kd = F.mse_loss(out_mem, bl_logits) if bl_logits is not None else 0.0

                            bl = 0.5 * l_curr + 0.5 * l_mem + 0.5 * l_kd
                            bl.backward()
                            optimizer.step()
                            replay_used += bx.size(0)

                            cur = bl.item()
                            if prev_bl is not None and abs(prev_bl - cur) < 0.01:
                                break
                            prev_bl = cur

                        with torch.no_grad():
                            task_base_probe_loss = F.cross_entropy(model(mx), my).item()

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

if __name__ == "__main__":
    print('Running Ultimate Two-Stage Gated Distillation (TS-GD) on Split-MNIST...')
    for s in [42, 43]:
        res = eval_ultimate_hybrid(seed=s)
        print(f"Seed {s} -> Acc: {res['final_average_accuracy']*100:.2f}% | Forgetting: {res['average_forgetting']*100:.2f}pp | Replay: {res['replay_used']} | Bursts: {res['sleep_bursts']} | Time: {res['wall_s']:.1f}s")
