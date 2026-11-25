import time
import numpy as np
import torch
import torch.nn.functional as F
from compare_two_stage_consolidation import build_model, get_split_loaders, ReservoirBuffer, final_layer_grad_cosine, evaluate_tasks, compute_metrics, set_seed

device = torch.device('cuda')

def eval_variant(variant='er_joint', epochs=3, seed=42):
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

                logits_new = model(x)
                if variant.startswith('ace'):
                    # ER-ACE masking during base training
                    mask = torch.full_like(logits_new, float('-inf'))
                    mask[:, tid*cpt:(tid+1)*cpt] = 0.0
                    loss = F.cross_entropy(logits_new + mask, y)
                else:
                    loss = F.cross_entropy(logits_new, y)

                loss.backward()
                optimizer.step()
                if variant.startswith('derpp'):
                    buf.add(x, y, logits_new.detach())
                else:
                    buf.add(x, y)

                # Gate check
                if len(buf) >= 32 and step % 10 == 0 and tid > 0:
                    trigger_checks += 1
                    mx, my, ml = buf.sample(32)

                    with torch.no_grad():
                        p_loss = F.cross_entropy(model(mx), my).item()

                    if task_base_probe_loss is None:
                        task_base_probe_loss = p_loss

                    spike = (p_loss - task_base_probe_loss) > 0.05
                    do_sleep = False
                    if spike:
                        model.zero_grad()
                        la = F.cross_entropy(model(x), y)
                        lb = F.cross_entropy(model(mx), my)
                        cos = final_layer_grad_cosine(model, la, lb)
                        model.zero_grad()
                        if cos < 0.05: # negative or conflicting alignment
                            do_sleep = True

                    if do_sleep:
                        sleep_bursts += 1
                        prev_bl = None
                        for _b in range(8):
                            bx, by, bl_logits = buf.sample(32)
                            optimizer.zero_grad()
                            # Joint burst
                            cx = torch.cat([x[:min(len(x), len(bx))], bx])
                            cy = torch.cat([y[:min(len(y), len(by))], by])
                            
                            if variant == 'derpp_joint' and bl_logits is not None:
                                out_mem = model(bx)
                                out_curr = model(x)
                                l_curr = F.cross_entropy(out_curr, y)
                                l_ce = F.cross_entropy(out_mem, by)
                                l_kd = F.mse_loss(out_mem, bl_logits)
                                bl = l_curr + 0.5 * l_ce + 0.5 * l_kd
                            elif variant == 'ace_joint':
                                out_curr = model(x)
                                mask = torch.full_like(out_curr, float('-inf'))
                                mask[:, tid*cpt:(tid+1)*cpt] = 0.0
                                l_curr = F.cross_entropy(out_curr + mask, y)
                                l_mem = F.cross_entropy(model(bx), by)
                                bl = l_curr + l_mem
                            else: # standard er joint
                                bl = F.cross_entropy(model(cx), cy)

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
    for v in ['er_joint', 'ace_joint', 'derpp_joint']:
        res = eval_variant(v)
        print(f"Variant: {v:15s} | Acc: {res['final_average_accuracy']*100:6.2f}% | Fgt: {res['average_forgetting']*100:6.2f}pp | Replay: {res['replay_used']:7d} | Bursts: {res['sleep_bursts']:3d} | Time: {res['wall_s']:.1f}s")
