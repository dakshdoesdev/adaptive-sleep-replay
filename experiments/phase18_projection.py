"""Detached, matched head calculations for Phase 18. W includes the bias column."""
import math
import time

import torch
from torch.nn import functional as F


def snapshot(head):
    return torch.cat((head.weight.detach(), head.bias.detach()[:, None]), dim=1)


def losses(z, y):
    """Per-row group, full and within losses in nats."""
    z = z.double()
    rows = torch.arange(len(y), device=y.device)
    pair = 2*(y//2)
    all_z = z.logsumexp(1)
    pair_z = torch.logaddexp(z[rows, pair], z[rows, pair+1])
    target = z[rows, y]
    return torch.stack((all_z-pair_z, all_z-target, pair_z-target), dim=1)


def references(x, w, y):
    z = x @ w.T
    outside = torch.arange(w.shape[0], device=w.device)[None, :]//2 != y[:, None]//2
    p = z.softmax(1)
    q = z.masked_fill(outside, -torch.inf).softmax(1)
    one = (torch.arange(w.shape[0], device=w.device)[None, :] == y[:, None]).to(z.dtype)
    b = (p-one).T @ x / len(x)
    h = (p-q).T @ x / len(x)
    return z, b, h


def dot(x, y):
    return (x.double()*y.double()).sum()


def candidate(w, star, ref):
    """Project the actual displacement. A zero or inactive reference leaves star exact."""
    g = w.double()-star.double()
    numerator = dot(ref, g)
    norm2 = dot(ref, ref)
    active = (numerator < 0) & (norm2 > 0)
    factor = numerator/torch.where(norm2 > 0, norm2, torch.ones_like(norm2))
    projected = (star.double()+factor*ref.double()).to(star.dtype)
    return torch.where(active, projected, star), active, numerator


@torch.no_grad()
def evaluate(x, y, w, star):
    """Six matrix products on the same rows. Never skip an inactive candidate."""
    z, b, h = references(x, w, y)
    B, active_b, pre_b = candidate(w, star, b)
    C, active_c, pre_c = candidate(w, star, h)
    weights = {'A': star, 'B': B, 'C': C}
    denom = (dot(b,b)*dot(h,h)).sqrt()
    cosine = dot(b,h)/torch.where(denom > 0, denom, torch.ones_like(denom))
    stats = dict(angle_defined=denom > 0,
                 angle_rad=torch.where(denom > 0, cosine.clamp(-1,1).acos(),
                                       torch.zeros_like(denom)),
                 active_B=active_b, active_C=active_c, pre_dot_B=pre_b, pre_dot_C=pre_c,
                 proposed_norm=(w.double()-star.double()).norm())
    base = losses(z, y).mean(0)
    groups = {}
    for name, post in weights.items():
        after = x @ post.T
        values = losses(after, y).mean(0)
        groups[name] = values[0]
        change = values-base
        d = w.double()-post.double()
        gd = dot(h, d)
        fd = dot(b, d)
        for key, v in zip('GHU', change.unbind()):
            stats[name+'_delta_'+key] = v
        stats[name+'_G'] = values[0]
        stats[name+'_removed_norm'] = (post.double()-star.double()).norm()
        stats[name+'_group_dot'] = gd
        stats[name+'_full_dot'] = fd
        stats[name+'_group_feasible'] = gd >= 0
        stats[name+'_group_feasible_rise'] = (gd >= 0) & (change[0] > 0)
        stats[name+'_full_feasible'] = fd >= 0
        stats[name+'_full_feasible_rise'] = (fd >= 0) & (change[1] > 0)
        stats[name+'_G_rise'] = change[0] > 0
        stats[name+'_G_residual'] = change[0]+gd
        stats[name+'_G_bound'] = (after.double()-z.double()).square().sum(1).mean()/4
    for k in 'AB':
        stats['C_minus_'+k] = groups['C']-groups[k]
    return weights, stats


@torch.no_grad()
def apply_head(head, before, features, y, arm):
    """The optimizer has already stepped. Only install the selected affine head."""
    star = snapshot(head)
    x = F.pad(features.float(), (0,1), value=1.)
    weights, stats = evaluate(x, y, before, star)
    selected = weights[arm]
    head.weight.copy_(selected[:, :-1])
    head.bias.copy_(selected[:, -1])
    stats['copy_error'] = (snapshot(head)-selected).abs().max()
    stats['sham_error'] = (weights['A']-star).abs().max()
    return stats


class Monitor:
    """One training hook, no stored feature history. Timing excludes optimizer work."""

    def __init__(self, model):
        self.calls = self.backward = 0
        self.seconds = 0.
        self.features = None
        self.hook = model.fc.register_forward_pre_hook(self.capture)

    def capture(self, head, inputs):
        if head.training:
            self.calls += 1
            if len(inputs[0]) == 160:
                if self.features is not None:
                    raise ValueError('duplicate capture')
                self.features = inputs[0][-32:].detach()

    def before(self, head):
        torch.cuda.synchronize()
        start = time.perf_counter()
        w = snapshot(head)
        torch.cuda.synchronize()
        self.seconds += time.perf_counter()-start
        return w

    def finish(self, model, opt, w, y, name, sums):
        torch.cuda.synchronize()
        start = time.perf_counter()
        if self.features is None or self.features.shape != (32,512):
            raise ValueError('feature shape')
        momentum = [opt.state[param]['momentum_buffer'] for param in model.fc.parameters()]
        saved = [v.clone() for v in momentum]
        stats = apply_head(model.fc, w, self.features, y, name)
        stats['momentum_error'] = torch.stack([(a-b).abs().max() for a,b in zip(saved, momentum)]).max()
        self.features = None
        values = torch.stack([v.double() for v in stats.values()]).tolist()
        for key, value in zip(stats, values):
            if not math.isfinite(value) or (key.endswith('_error') and value != 0):
                raise ValueError('invalid head statistic '+key)
            sums[key] = sums.get(key, 0.) + value
        sums['steps'] = sums.get('steps', 0)+1
        self.seconds += time.perf_counter()-start
