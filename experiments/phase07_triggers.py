#!/usr/bin/env python3
"""phase07_triggers.py — Parameter Dynamics, Logit Drift, Two-Stage ACE & FLOP Counting.

Daksh Verma (BCA AI, Chitkara University)
Repository: adaptive-sleep-replay
Phase 07: Adaptive Trigger Engineering and Consolidation Invariants.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Parameter-Update Dynamics Trigger (EMA, Variance, Dynamic Thresholding)
# ==============================================================================

class ParameterUpdateDynamicsTrigger:
    """Tracks parameter update dynamics using Exponential Moving Average and Variance.

    Triggers a sleep/consolidation event when the current update magnitude deviates
    significantly from historical update statistics (e.g. update norm > mean + k * std).
    """

    def __init__(
        self,
        ema_decay: float = 0.9,
        std_threshold: float = 2.0,
        min_warmup_steps: int = 5,
        cooldown_steps: int = 10,
        rel_threshold: float | None = None,
        eps: float = 1e-8,
    ) -> None:
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
        if std_threshold < 0:
            raise ValueError(f"std_threshold must be non-negative, got {std_threshold}")
        if min_warmup_steps < 0:
            raise ValueError(f"min_warmup_steps must be >= 0, got {min_warmup_steps}")
        if cooldown_steps < 0:
            raise ValueError(f"cooldown_steps must be >= 0, got {cooldown_steps}")

        self.ema_decay = ema_decay
        self.std_threshold = std_threshold
        self.min_warmup_steps = min_warmup_steps
        self.cooldown_steps = cooldown_steps
        self.rel_threshold = rel_threshold
        self.eps = eps

        self.step_count: int = 0
        self.last_trigger_step: int | None = None
        self.mean: float = 0.0
        self.var: float = 0.0

    @staticmethod
    def compute_update_norm(
        curr_params: Sequence[torch.Tensor] | torch.Tensor,
        prev_params: Sequence[torch.Tensor] | torch.Tensor | None = None,
    ) -> float:
        """Compute L2 norm of parameter update (delta = curr - prev).

        If prev_params is None, computes the L2 norm of curr_params directly.
        """
        if isinstance(curr_params, torch.Tensor):
            curr_list = [curr_params]
        else:
            curr_list = list(curr_params)

        if prev_params is None:
            total_sq = sum(torch.sum(p.detach().float() ** 2).item() for p in curr_list)
            return float(math.sqrt(max(0.0, total_sq)))

        if isinstance(prev_params, torch.Tensor):
            prev_list = [prev_params]
        else:
            prev_list = list(prev_params)

        if len(curr_list) != len(prev_list):
            raise ValueError(
                f"Parameter list length mismatch: {len(curr_list)} vs {len(prev_list)}"
            )

        total_sq = 0.0
        for cp, pp in zip(curr_list, prev_list):
            if cp.shape != pp.shape:
                raise ValueError(f"Shape mismatch: {cp.shape} vs {pp.shape}")
            delta = (cp.detach().float() - pp.detach().float())
            total_sq += torch.sum(delta ** 2).item()

        return float(math.sqrt(max(0.0, total_sq)))

    def update(self, update_magnitude: float) -> tuple[bool, dict[str, float]]:
        """Update running statistics with current update magnitude and evaluate trigger.

        Returns:
            (should_trigger, diagnostic_stats)
        """
        if update_magnitude < 0.0:
            raise ValueError(f"update_magnitude must be >= 0, got {update_magnitude}")

        self.step_count += 1
        std = math.sqrt(self.var)

        # Check conditions against current baseline
        in_warmup = self.step_count <= self.min_warmup_steps
        in_cooldown = (
            self.last_trigger_step is not None
            and (self.step_count - self.last_trigger_step) <= self.cooldown_steps
        )

        spike_detected = False
        threshold_val = self.mean + self.std_threshold * std

        if not in_warmup:
            if self.std_threshold > 0:
                if update_magnitude > threshold_val:
                    spike_detected = True
            if self.rel_threshold is not None:
                rel_shift = (update_magnitude - self.mean) / (abs(self.mean) + self.eps)
                if rel_shift > self.rel_threshold:
                    spike_detected = True

        should_trigger = spike_detected and not in_cooldown

        # Robust statistics: do not contaminate normal baseline stats with cooldown outliers
        if not in_cooldown:
            if self.step_count == 1:
                self.mean = float(update_magnitude)
                self.var = 0.0
            else:
                delta = update_magnitude - self.mean
                self.mean = self.ema_decay * self.mean + (1.0 - self.ema_decay) * update_magnitude
                sq_err = delta * (update_magnitude - self.mean)
                self.var = max(0.0, self.ema_decay * self.var + (1.0 - self.ema_decay) * sq_err)

        if should_trigger:
            self.last_trigger_step = self.step_count

        diagnostics = {
            "step": float(self.step_count),
            "update_magnitude": float(update_magnitude),
            "mean": float(self.mean),
            "var": float(self.var),
            "std": float(std),
            "threshold": float(threshold_val),
            "in_warmup": float(in_warmup),
            "in_cooldown": float(in_cooldown),
            "triggered": float(should_trigger),
        }
        return should_trigger, diagnostics

    def reset(self) -> None:
        """Reset internal stats to initial state."""
        self.step_count = 0
        self.last_trigger_step = None
        self.mean = 0.0
        self.var = 0.0


# ==============================================================================
# 2. Cached-Logit Drift Calculation
# ==============================================================================

def calculate_cached_logit_drift(
    current_logits: torch.Tensor,
    cached_logits: torch.Tensor,
    metric: str = "mse",
    temperature: float = 1.0,
) -> float:
    """Calculate drift between current network logits and cached reference logits.

    Args:
        current_logits: Tensor of shape (B, C) from current model forward pass.
        cached_logits: Tensor of shape (B, C) recorded when samples were buffered.
        metric: 'mse', 'rmse', 'l1', 'kl', or 'cosine'.
        temperature: Temperature for softmax in 'kl' metric.

    Returns:
        Scalar drift value (float >= 0.0).
    """
    if current_logits.shape != cached_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: {current_logits.shape} vs {cached_logits.shape}"
        )
    if current_logits.numel() == 0:
        return 0.0

    curr = current_logits.detach().float()
    cached = cached_logits.detach().float()

    if metric == "mse":
        drift = F.mse_loss(curr, cached).item()
    elif metric == "rmse":
        drift = math.sqrt(max(0.0, F.mse_loss(curr, cached).item()))
    elif metric == "l1":
        drift = F.l1_loss(curr, cached).item()
    elif metric == "kl":
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        log_p_curr = F.log_softmax(curr / temperature, dim=-1)
        p_cached = F.softmax(cached / temperature, dim=-1)
        # KL divergence: KL(p_cached || p_curr)
        drift = F.kl_div(log_p_curr, p_cached, reduction="batchmean").item()
    elif metric == "cosine":
        # Cosine distance: 1 - cosine_similarity
        cos = F.cosine_similarity(curr, cached, dim=-1)
        drift = float((1.0 - cos).mean().item())
    else:
        raise ValueError(f"Unsupported metric: {metric}. Choose 'mse', 'rmse', 'l1', 'kl', or 'cosine'.")

    return max(0.0, float(drift))


def evaluate_logit_drift_trigger(
    current_logits: torch.Tensor,
    cached_logits: torch.Tensor,
    threshold: float,
    metric: str = "mse",
    temperature: float = 1.0,
) -> tuple[bool, float]:
    """Evaluate whether cached-logit drift exceeds threshold to trigger sleep consolidation."""
    if threshold < 0:
        raise ValueError(f"threshold must be >= 0, got {threshold}")
    drift = calculate_cached_logit_drift(current_logits, cached_logits, metric=metric, temperature=temperature)
    should_trigger = bool(drift > threshold)
    return should_trigger, drift


# ==============================================================================
# 3. Two-Stage ACE Masking Logic & Momentum Buffer Flush
# ==============================================================================

def apply_ace_wake_mask(
    logits: torch.Tensor,
    task_id: int,
    classes_per_task: int,
) -> torch.Tensor:
    """Apply ER-ACE asymmetric class mask during wake training step.

    Masks out all past and future classes with -inf, so softmax denominator only
    sums over current task classes.
    """
    if task_id < 0 or classes_per_task <= 0:
        raise ValueError(f"Invalid task_id ({task_id}) or classes_per_task ({classes_per_task})")

    c_lo = task_id * classes_per_task
    c_hi = (task_id + 1) * classes_per_task
    num_classes = logits.size(-1)

    if c_lo >= num_classes:
        raise ValueError(f"Task range [{c_lo}, {c_hi}) exceeds num_classes {num_classes}")

    c_hi = min(c_hi, num_classes)

    mask = torch.full_like(logits, float("-inf"))
    mask[..., c_lo:c_hi] = 0.0
    return logits + mask


def compute_ace_wake_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    task_id: int,
    classes_per_task: int,
) -> torch.Tensor:
    """Compute cross-entropy loss with ER-ACE wake masking."""
    masked_logits = apply_ace_wake_mask(logits, task_id, classes_per_task)
    return F.cross_entropy(masked_logits, targets)


def flush_momentum_buffer(optimizer: torch.optim.Optimizer) -> int:
    """Flush momentum buffer in SGD/Adam to clear task-specific wake inertia.

    Returns:
        Number of parameter momentum buffers zeroed.
    """
    flushed_count = 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            state = optimizer.state.get(p, None)
            if state is not None and "momentum_buffer" in state:
                buf = state["momentum_buffer"]
                if buf is not None:
                    buf.zero_()
                    flushed_count += 1
    return flushed_count


def compute_unmasked_sleep_loss(
    model: nn.Module,
    wake_x: torch.Tensor,
    wake_y: torch.Tensor,
    buf_x: torch.Tensor,
    buf_y: torch.Tensor,
) -> torch.Tensor:
    """Compute unmasked joint cross-entropy loss during sleep consolidation burst.

    Jointly optimizes incoming task sample trace + buffered exemplars across all classes.
    """
    n_wake = min(wake_x.size(0), buf_x.size(0))
    joint_x = torch.cat([wake_x[:n_wake], buf_x], dim=0)
    joint_y = torch.cat([wake_y[:n_wake], buf_y], dim=0)
    out = model(joint_x)
    return F.cross_entropy(out, joint_y)


# ==============================================================================
# 4. Exact FLOP Counting Invariants (Forward = 1 FLOP unit, Backward = 2 FLOP units)
# ==============================================================================

def compute_exact_flops(
    fwd_flops_per_sample: float,
    train_fwd: int,
    train_bwd: int,
    probe_fwd: int = 0,
    gcheck_fwd: int = 0,
    gcheck_bwd: int = 0,
    replay_fwd: int = 0,
    replay_bwd: int = 0,
) -> dict[str, float]:
    """Calculate exact FLOP counts following deep learning complexity invariants.

    Invariants:
    - Forward pass = 1.0 * fwd_flops_per_sample
    - Backward pass = 2.0 * fwd_flops_per_sample
    - Total FLOPs = Train FLOPs + Monitoring FLOPs + Replay FLOPs
    """
    if fwd_flops_per_sample < 0:
        raise ValueError(f"fwd_flops_per_sample must be >= 0, got {fwd_flops_per_sample}")
    counts = [train_fwd, train_bwd, probe_fwd, gcheck_fwd, gcheck_bwd, replay_fwd, replay_bwd]
    if any(c < 0 for c in counts):
        raise ValueError(f"All sample counts must be non-negative: {counts}")

    f = float(fwd_flops_per_sample)

    train_flops = f * train_fwd + 2.0 * f * train_bwd
    monitoring_flops = f * (probe_fwd + gcheck_fwd) + 2.0 * f * gcheck_bwd
    replay_flops = f * replay_fwd + 2.0 * f * replay_bwd

    total_fwd_samples = train_fwd + probe_fwd + gcheck_fwd + replay_fwd
    total_bwd_samples = train_bwd + gcheck_bwd + replay_bwd
    total_flops = f * total_fwd_samples + 2.0 * f * total_bwd_samples

    return {
        "fwd_flops_per_sample": f,
        "total_fwd_samples": float(total_fwd_samples),
        "total_bwd_samples": float(total_bwd_samples),
        "train_flops": train_flops,
        "monitoring_flops": monitoring_flops,
        "replay_flops": replay_flops,
        "total_flops": total_flops,
    }


def verify_flop_invariants(metrics: dict[str, float], tol: float = 1e-6) -> bool:
    """Verify that FLOP metrics strictly respect conservation and non-negativity laws."""
    required = ["train_flops", "monitoring_flops", "replay_flops", "total_flops"]
    for k in required:
        if k not in metrics:
            raise KeyError(f"Missing required metric: {k}")
        if metrics[k] < 0.0:
            return False

    sum_components = (
        metrics["train_flops"] + metrics["monitoring_flops"] + metrics["replay_flops"]
    )
    if not math.isclose(sum_components, metrics["total_flops"], rel_tol=tol, abs_tol=tol):
        return False

    if metrics["monitoring_flops"] > metrics["total_flops"] + tol:
        return False

    return True
