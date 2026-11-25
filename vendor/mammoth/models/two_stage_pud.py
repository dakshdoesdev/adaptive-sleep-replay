# Copyright 2026-present, Daksh Verma (Chitkara University).
# All rights reserved.
# Licensed under the MIT License.

import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.er_ace import CustomLinear
from models.utils.continual_model import ContinualModel
from utils.args import add_rehearsal_args, ArgumentParser
from utils.buffer import Buffer

# Exact per-sample FLOPs measured via PyTorch FlopCounterMode on Mammoth ResNet-18 (3x32x32).
RESNET18_CIFAR_FWD_FLOPS = 1_110_845_440.0
RESNET18_CIFAR_BWD_FLOPS = 2_218_151_936.0
RESNET18_CIFAR_L4_BWD_FLOPS = 494_948_352.0


class TwoStageConsolidationBase(ContinualModel):
    """
    Base class for Event-Driven Sleep Replay Consolidation in Mammoth.
    Supports Parameter Update Dynamics (PUD, including FOREVER-style std+model-time),
    Cached Logit Drift (CLD), Asymmetric Wake Masking + Cosine Classifier (ACE-Sleep),
    Classical Two-Stage Joint Gating, Memory-Only Consolidation, and Periodic Controls.
    """
    NAME = 'two_stage_base'
    COMPATIBILITY = ['class-il', 'domain-il', 'task-il', 'general-continual']

    @staticmethod
    def get_parser(parser) -> ArgumentParser:
        add_rehearsal_args(parser)
        parser.add_argument('--trigger_type', type=str, default='pud',
                            choices=['pud', 'cld', 'two_stage_joint', 'two_stage_mem',
                                     'periodic_matched', 'periodic_gflop_matched'],
                            help='Type of trigger mechanism to use.')
        parser.add_argument('--gate_interval', type=int, default=10,
                            help='Step interval between probe trigger checks (CLD / Two-Stage).')
        parser.add_argument('--probe_batch_size', type=int, default=32,
                            help='Number of memory samples for forward probe.')
        parser.add_argument('--burst_steps', type=int, default=12,
                            help='Max consolidation optimization steps per triggered burst.')
        parser.add_argument('--burst_batch_size', type=int, default=32,
                            help='Batch size of memory samples during consolidation bursts.')
        parser.add_argument('--burst_curr_ratio', type=float, default=1.0,
                            help='Ratio of burst_batch_size taken from current batch as anchor.')
        parser.add_argument('--loss_threshold', type=float, default=1.25,
                            help='Relative loss increase factor to trigger Stage 2.')
        parser.add_argument('--grad_cos_threshold', type=float, default=-0.1,
                            help='Cosine alignment threshold for Stage 2 gradient check.')
        parser.add_argument('--pud_mode', type=str, default='ema_ratio',
                            choices=['ema_ratio', 'std_tau'],
                            help='PUD rule: legacy ema_ratio or FOREVER-style std_tau.')
        parser.add_argument('--pud_factor', type=float, default=1.5,
                            help='Gradient norm spike multiplier for ema_ratio PUD trigger.')
        parser.add_argument('--pud_std_k', type=float, default=1.5,
                            help='Std-dev multiplier for std_tau PUD spike detection.')
        parser.add_argument('--pud_tau_budget', type=float, default=10.0,
                            help='Normalized cumulative update distance before periodic drift consolidation.')
        parser.add_argument('--pud_cooldown', type=int, default=0,
                            help='Minimum steps between consolidation bursts (0 disables cooldown).')
        parser.add_argument('--cld_threshold', type=float, default=0.85,
                            help='Cosine similarity threshold for Cached Logit Drift trigger.')
        parser.add_argument('--sleep_lr', type=float, default=0.01,
                            help='Learning rate for consolidation burst optimizer.')
        parser.add_argument('--use_ace_wake', type=int, default=0,
                            help='Apply Asymmetric Cross-Entropy masking during wake pass (1=on).')
        parser.add_argument('--use_cosine_classifier', type=int, default=0,
                            help='Replace backbone classifier with L2 cosine CustomLinear (1=on).')
        parser.add_argument('--alpha_kd', type=float, default=0.0,
                            help='Dark knowledge logit MSE distillation weight during consolidation bursts.')
        parser.add_argument('--task_start_burst', type=int, default=0,
                            help='Trigger an immediate anchor consolidation burst at start of each task > 0.')
        parser.add_argument('--replay_after_task0', type=int, default=0,
                            help='Skip consolidation triggers during task 0 when buffer only holds current task.')
        parser.add_argument('--burst_freeze_early', type=int, default=0,
                            help='Freeze conv1-layer3 during consolidation burst, updating layer4+classifier only.')
        parser.add_argument('--burst_early_exit', type=int, default=1,
                            help='Early exit consolidation burst if relative loss reduction < 1% after step 2.')
        parser.add_argument('--sample_selection', type=str, default='reservoir',
                            choices=['reservoir', 'balancoir', 'labrs'],
                            help='Buffer sample selection strategy.')
        parser.add_argument('--periodic_interval', type=int, default=20,
                            help='Step interval for periodic_matched control.')
        parser.add_argument('--periodic_interval_flops', type=int, default=16,
                            help='Step interval for periodic_gflop_matched control.')
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        if getattr(args, 'use_cosine_classifier', 0) and hasattr(backbone, 'classifier'):
            backbone.classifier = CustomLinear(backbone.classifier.in_features, backbone.classifier.out_features)
        super().__init__(backbone, loss, args, transform, dataset=dataset)
        sel = getattr(self.args, 'sample_selection', 'reservoir')
        self.buffer = Buffer(self.args.buffer_size, sample_selection_strategy=sel)

        # Trigger & Monitoring Accounting State
        self.trigger_type = getattr(self.args, 'trigger_type', 'pud')
        self.step_count = 0
        self.last_burst_step = None
        self.burst_count = 0
        self.total_burst_steps = 0
        self.wake_samples_count = 0
        self.replay_samples_count = 0
        self.burst_curr_samples_count = 0
        self.monitoring_flops = 0.0
        self.replay_flops = 0.0
        self.sleep_opt = None
        self.seen_so_far = torch.tensor([]).long().to(self.device)

        # PUD state (EMA mean, variance, cumulative model-time tau)
        self.grad_norm_ema = None
        self.grad_norm_var = 0.0
        self.grad_norm_ema_alpha = 0.1
        self.cum_model_time_norm = 0.0

        # CLD & Two-stage state
        self.probe_loss_baseline = None

        # Exact measured ResNet-18 CIFAR-10 FLOPs per sample
        self.num_params = sum(p.numel() for p in self.net.parameters())
        self.forward_flops_per_sample = RESNET18_CIFAR_FWD_FLOPS
        self.backward_flops_per_sample = RESNET18_CIFAR_BWD_FLOPS
        self.l4_backward_flops_per_sample = RESNET18_CIFAR_L4_BWD_FLOPS

    def get_monitoring_flops(self) -> float:
        """Added forward/backward probe FLOPs incurred strictly by trigger evaluation."""
        return self.monitoring_flops

    def get_compute_summary(self) -> dict:
        """Returns exact FLOP and sample counters accumulated during training."""
        wake_flops = self.wake_samples_count * (self.forward_flops_per_sample + self.backward_flops_per_sample)
        total_flops = wake_flops + self.replay_flops + self.monitoring_flops
        return {
            'model': self.NAME,
            'wake_samples': int(self.wake_samples_count),
            'replay_samples': int(self.replay_samples_count),
            'burst_curr_samples': int(self.burst_curr_samples_count),
            'burst_count': int(self.burst_count),
            'total_burst_steps': int(self.total_burst_steps),
            'wake_gflops': round(wake_flops / 1e9, 3),
            'replay_gflops': round(self.replay_flops / 1e9, 3),
            'monitoring_gflops': round(self.monitoring_flops / 1e9, 3),
            'total_gflops': round(total_flops / 1e9, 3),
        }

    def begin_task(self, dataset) -> None:
        self._task_first_step = True

    def end_task(self, dataset) -> None:
        if hasattr(self, 'n_tasks') and self.current_task == self.n_tasks - 1:
            print(f"[COMPUTE_SUMMARY] {json.dumps(self.get_compute_summary())}", flush=True)

    def _in_cooldown(self) -> bool:
        cd = getattr(self.args, 'pud_cooldown', 0)
        if cd <= 0 or self.last_burst_step is None:
            return False
        return (self.step_count - self.last_burst_step) < cd

    def _evaluate_pud_trigger(self) -> bool:
        """Zero-FLOP trigger reusing already-computed wake gradients."""
        grads = [p.grad for p in self.net.parameters() if p.grad is not None]
        if not grads:
            return False
        current_norm = torch.norm(torch.stack([torch.norm(g.detach(), 2) for g in grads]), 2).item()
        mode = getattr(self.args, 'pud_mode', 'ema_ratio')

        if mode == 'ema_ratio':
            if self.grad_norm_ema is None:
                self.grad_norm_ema = current_norm
                return False
            should_fire = (current_norm > self.args.pud_factor * self.grad_norm_ema) and not self._in_cooldown()
            self.grad_norm_ema = (1.0 - self.grad_norm_ema_alpha) * self.grad_norm_ema + self.grad_norm_ema_alpha * current_norm
            return should_fire

        # FOREVER-inspired std + cumulative model-time tau rule
        if self.grad_norm_ema is None:
            self.grad_norm_ema = current_norm
            self.grad_norm_var = 0.0
            return False

        self.cum_model_time_norm += current_norm
        std = math.sqrt(max(0.0, self.grad_norm_var))
        spike_thresh = self.grad_norm_ema + getattr(self.args, 'pud_std_k', 1.5) * std
        tau_budget = getattr(self.args, 'pud_tau_budget', 10.0) * (abs(self.grad_norm_ema) + 1e-8)

        spike_hit = self.step_count > 5 and current_norm > spike_thresh
        tau_hit = self.step_count > 5 and self.cum_model_time_norm >= tau_budget
        should_fire = (spike_hit or tau_hit) and not self._in_cooldown()

        if not self._in_cooldown():
            delta = current_norm - self.grad_norm_ema
            self.grad_norm_ema = (1.0 - self.grad_norm_ema_alpha) * self.grad_norm_ema + self.grad_norm_ema_alpha * current_norm
            sq_err = delta * (current_norm - self.grad_norm_ema)
            self.grad_norm_var = max(0.0, (1.0 - self.grad_norm_ema_alpha) * self.grad_norm_var + self.grad_norm_ema_alpha * sq_err)

        if should_fire:
            self.cum_model_time_norm = 0.0
        return should_fire

    def check_trigger(self, inputs, labels, outputs, loss) -> bool:
        """Evaluates trigger condition according to selected strategy."""
        if self.buffer.is_empty():
            return False
        if getattr(self.args, 'replay_after_task0', 0) and self.current_task == 0:
            return False

        if getattr(self.args, 'task_start_burst', 0) and getattr(self, '_task_first_step', False) and self.current_task > 0:
            self._task_first_step = False
            return True
        self._task_first_step = False

        if self.trigger_type == 'pud':
            return self._evaluate_pud_trigger()

        elif self.trigger_type == 'cld':
            if self.step_count % self.args.gate_interval != 0 or self._in_cooldown():
                return False

            probe_size = min(16, len(self.buffer))
            eval_tf = getattr(self, 'normalization_transform', None) or self.transform
            buf_data = self.buffer.get_data(probe_size, transform=eval_tf, device=self.device)
            buf_inputs = buf_data[0]
            buf_logits = buf_data[2] if len(buf_data) > 2 else None

            was_training = self.net.training
            self.net.eval()
            try:
                if buf_logits is None:
                    with torch.no_grad():
                        buf_logits = self.net(buf_inputs).detach()
                self.monitoring_flops += probe_size * self.forward_flops_per_sample
                with torch.no_grad():
                    current_logits = self.net(buf_inputs)
                    cos_sim = F.cosine_similarity(current_logits, buf_logits, dim=-1).mean().item()
            finally:
                self.net.train(was_training)
            return cos_sim < self.args.cld_threshold

        elif self.trigger_type in ['two_stage_joint', 'two_stage_mem']:
            if self.step_count % self.args.gate_interval != 0:
                return False

            probe_size = min(self.args.probe_batch_size, len(self.buffer))
            eval_tf = getattr(self, 'normalization_transform', None) or self.transform
            buf_data = self.buffer.get_data(probe_size, transform=eval_tf, device=self.device)
            buf_inputs, buf_labels = buf_data[0], buf_data[1]

            was_training = self.net.training
            self.net.eval()
            try:
                self.monitoring_flops += probe_size * self.forward_flops_per_sample
                with torch.no_grad():
                    probe_outputs = self.net(buf_inputs)
                    probe_loss = self.loss(probe_outputs, buf_labels).item()

                if self.probe_loss_baseline is None:
                    self.probe_loss_baseline = probe_loss
                    return False

                if probe_loss <= self.args.loss_threshold * self.probe_loss_baseline:
                    self.probe_loss_baseline = 0.9 * self.probe_loss_baseline + 0.1 * probe_loss
                    return False

                final_params = list(self.net.classifier.parameters()) if hasattr(self.net, 'classifier') else list(self.net.parameters())[-2:]
                self.monitoring_flops += probe_size * (self.forward_flops_per_sample + self.backward_flops_per_sample)

                probe_out = self.net(buf_inputs)
                p_loss = self.loss(probe_out, buf_labels)
                mem_grads = torch.autograd.grad(p_loss, final_params, retain_graph=False, create_graph=False)

                curr_grads = [p.grad for p in final_params if p.grad is not None]
                if len(curr_grads) != len(mem_grads):
                    return False

                flat_curr = torch.cat([g.view(-1) for g in curr_grads])
                flat_mem = torch.cat([g.view(-1) for g in mem_grads])
                cos_sim = F.cosine_similarity(flat_curr.unsqueeze(0), flat_mem.unsqueeze(0)).item()
                self.probe_loss_baseline = 0.9 * self.probe_loss_baseline + 0.1 * probe_loss
                return cos_sim < self.args.grad_cos_threshold
            finally:
                self.net.train(was_training)

        elif self.trigger_type == 'periodic_matched':
            return (self.step_count % self.args.periodic_interval == 0)

        elif self.trigger_type == 'periodic_gflop_matched':
            return (self.step_count % self.args.periodic_interval_flops == 0)

        return False

    def execute_consolidation_burst(self, current_inputs, current_labels):
        """
        Executes bounded sleep consolidation burst over memory buffer (+ current-task anchor).
        Supports dark logit distillation, decoupled sleep_lr, selective subnetwork rehearsal, and early exit.
        """
        self.burst_count += 1
        self.last_burst_step = self.step_count
        burst_bs = min(self.args.burst_batch_size, len(self.buffer))
        sleep_lr = getattr(self.args, 'sleep_lr', 0.01)
        freeze_early = getattr(self.args, 'burst_freeze_early', 0)
        alpha_kd = getattr(self.args, 'alpha_kd', 0.0)
        curr_ratio = getattr(self.args, 'burst_curr_ratio', 1.0)

        orig_grad_states = {}
        frozen_modules = []
        if freeze_early:
            early_names = ('conv1', 'bn1', 'maxpool', 'layer1', 'layer2', 'layer3')
            has_resnet_early = any(hasattr(self.net, n) for n in early_names)
            if has_resnet_early:
                for n in early_names:
                    mod = getattr(self.net, n, None)
                    if mod is not None:
                        frozen_modules.append((mod, mod.training))
                        mod.eval()
                        for p in mod.parameters():
                            orig_grad_states[id(p)] = (p, p.requires_grad)
                            p.requires_grad = False
            else:
                for name, p in self.net.named_parameters():
                    orig_grad_states[id(p)] = (p, p.requires_grad)
                    if not any(k in name for k in ['layer4', 'classifier', 'fc', 'linear', 'head', 'last']):
                        p.requires_grad = False

        if self.sleep_opt is None:
            self.sleep_opt = torch.optim.SGD(self.net.parameters(), lr=sleep_lr)
        else:
            for pg in self.sleep_opt.param_groups:
                pg['lr'] = sleep_lr

        bwd_per_sample = self.l4_backward_flops_per_sample if freeze_early else self.backward_flops_per_sample
        prev_loss = None
        try:
            for step in range(self.args.burst_steps):
                self.sleep_opt.zero_grad()

                if self.trigger_type == 'two_stage_mem':
                    buf_data = self.buffer.get_data(burst_bs, transform=self.transform, device=self.device)
                    buf_inputs, buf_labels = buf_data[0], buf_data[1]
                    outputs = self.net(buf_inputs)
                    burst_loss = self.loss(outputs, buf_labels)
                    self.replay_samples_count += burst_bs
                    step_samples = burst_bs
                else:
                    buf_data = self.buffer.get_data(burst_bs, transform=self.transform, device=self.device)
                    buf_inputs, buf_labels = buf_data[0], buf_data[1]
                    buf_logits = buf_data[2] if len(buf_data) > 2 else None
                    buf_tl = buf_data[3] if len(buf_data) > 3 else None

                    target_curr = max(1, int(round(burst_bs * curr_ratio)))
                    curr_slice_size = min(target_curr, current_inputs.size(0))
                    joint_inputs = torch.cat([current_inputs[:curr_slice_size], buf_inputs])
                    joint_labels = torch.cat([current_labels[:curr_slice_size], buf_labels])

                    outputs = self.net(joint_inputs)
                    burst_loss = self.loss(outputs, joint_labels)
                    if alpha_kd > 0.0 and buf_logits is not None:
                        buf_outputs = outputs[curr_slice_size:]
                        if buf_tl is not None and isinstance(self.cpt, int):
                            valid_cols = (buf_tl.unsqueeze(1) + 1) * self.cpt
                            col_idx = torch.arange(buf_outputs.size(1), device=buf_outputs.device).unsqueeze(0)
                            kd_mask = (col_idx < valid_cols).to(buf_outputs.dtype)
                            sq_diff = ((buf_outputs - buf_logits) ** 2) * kd_mask
                            burst_loss = burst_loss + alpha_kd * (sq_diff.sum() / kd_mask.sum().clamp(min=1.0))
                        else:
                            burst_loss = burst_loss + alpha_kd * F.mse_loss(buf_outputs, buf_logits)

                    self.replay_samples_count += burst_bs
                    self.burst_curr_samples_count += curr_slice_size
                    step_samples = curr_slice_size + burst_bs

                self.replay_flops += step_samples * (self.forward_flops_per_sample + bwd_per_sample)
                self.total_burst_steps += 1

                burst_loss.backward()
                self.sleep_opt.step()

                curr_loss_val = burst_loss.item()
                if getattr(self.args, 'burst_early_exit', 1) and prev_loss is not None:
                    rel_gain = (prev_loss - curr_loss_val) / (abs(prev_loss) + 1e-8)
                    if rel_gain < 0.01 and step >= 2:
                        break
                prev_loss = curr_loss_val
        finally:
            for mod, was_train in frozen_modules:
                mod.train(was_train)
            for p, req in orig_grad_states.values():
                p.requires_grad = req

    def _compute_wake_loss(self, raw_logits, labels):
        """Computes CE loss with optional ER-ACE asymmetric masking on streaming batch."""
        if not getattr(self.args, 'use_ace_wake', 0):
            return self.loss(raw_logits, labels)

        if self.seen_so_far.device != labels.device:
            self.seen_so_far = self.seen_so_far.to(labels.device)
        present = labels.unique()
        self.seen_so_far = torch.cat([self.seen_so_far, present]).unique()

        if self.current_task > 0:
            mask = torch.zeros_like(raw_logits)
            mask[:, present] = 1
            max_seen = int(self.seen_so_far.max().item())
            if max_seen < (raw_logits.size(1) - 1):
                mask[:, max_seen:] = 1
            masked_logits = raw_logits.masked_fill(mask == 0, -1e9)
            return self.loss(masked_logits, labels)
        return self.loss(raw_logits, labels)

    def observe(self, inputs, labels, not_aug_inputs, epoch=None):
        self.step_count += 1
        self.wake_samples_count += inputs.size(0)
        self.opt.zero_grad()

        # 1. Standard wake forward pass (keep unmasked raw logits for buffer/CLD/KD)
        raw_logits = self.net(inputs)
        loss = self._compute_wake_loss(raw_logits, labels)

        # 2. Wake backward pass
        loss.backward()

        # 3. Evaluate event-driven trigger using wake gradients before applying wake step
        should_consolidate = self.check_trigger(inputs, labels, raw_logits, loss)
        self.opt.step()

        # 4. Execute surgical consolidation burst if triggered
        if should_consolidate:
            self.execute_consolidation_burst(inputs, labels)

        # 5. Buffer admission with unmasked logits and task index for causal KD masking
        task_ids = torch.full((labels.size(0),), self.current_task, dtype=torch.long, device=labels.device)
        self.buffer.add_data(examples=not_aug_inputs, labels=labels, logits=raw_logits.detach(), task_labels=task_ids)

        return loss.item()


class TwoStagePud(TwoStageConsolidationBase):
    """Parameter Update Dynamics (PUD): Reuses wake gradients without extra network passes."""
    NAME = 'two_stage_pud'

    def __init__(self, backbone, loss, args, transform, dataset=None):
        args.trigger_type = 'pud'
        super().__init__(backbone, loss, args, transform, dataset=dataset)


class TwoStageCld(TwoStageConsolidationBase):
    """Cached Logit Drift (CLD): Micro-probe logit drift monitoring."""
    NAME = 'two_stage_cld'

    def __init__(self, backbone, loss, args, transform, dataset=None):
        args.trigger_type = 'cld'
        super().__init__(backbone, loss, args, transform, dataset=dataset)


class TwoStageAcePud(TwoStageConsolidationBase):
    """Upgraded Event-Driven Sleep Consolidation: Cosine+ACE Wake + Zero-FLOP std+tau PUD + Dark KD Bursts."""
    NAME = 'two_stage_ace_pud'

    @staticmethod
    def get_parser(parser) -> ArgumentParser:
        parser = TwoStageConsolidationBase.get_parser(parser)
        parser.set_defaults(
            trigger_type='pud',
            pud_mode='std_tau',
            pud_std_k=1.5,
            pud_tau_budget=8.0,
            pud_cooldown=5,
            burst_steps=4,
            burst_batch_size=32,
            burst_curr_ratio=0.25,
            sleep_lr=0.08,
            use_ace_wake=1,
            use_cosine_classifier=1,
            alpha_kd=0.25,
            task_start_burst=1,
            replay_after_task0=1,
            burst_early_exit=1,
        )
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        args.trigger_type = 'pud'
        super().__init__(backbone, loss, args, transform, dataset=dataset)


class TwoStageAceCld(TwoStageConsolidationBase):
    """Upgraded Micro-Probe Consolidation: Cosine+ACE Wake + CLD Micro-Probe + Dark KD Bursts."""
    NAME = 'two_stage_ace_cld'

    @staticmethod
    def get_parser(parser) -> ArgumentParser:
        parser = TwoStageConsolidationBase.get_parser(parser)
        parser.set_defaults(
            trigger_type='cld',
            gate_interval=10,
            cld_threshold=0.95,
            pud_cooldown=5,
            burst_steps=4,
            burst_batch_size=32,
            burst_curr_ratio=0.25,
            sleep_lr=0.08,
            use_ace_wake=1,
            use_cosine_classifier=1,
            alpha_kd=0.25,
            task_start_burst=1,
            replay_after_task0=1,
            burst_early_exit=1,
        )
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        args.trigger_type = 'cld'
        super().__init__(backbone, loss, args, transform, dataset=dataset)


class TwoStageJoint(TwoStageConsolidationBase):
    """Classical Two-Stage Gated Joint Consolidation."""
    NAME = 'two_stage_joint'

    def __init__(self, backbone, loss, args, transform, dataset=None):
        args.trigger_type = 'two_stage_joint'
        super().__init__(backbone, loss, args, transform, dataset=dataset)


class TwoStageMem(TwoStageConsolidationBase):
    """Two-Stage Memory-Only Consolidation (Demonstrating Reciprocal Forgetting Collapse)."""
    NAME = 'two_stage_mem'

    def __init__(self, backbone, loss, args, transform, dataset=None):
        args.trigger_type = 'two_stage_mem'
        super().__init__(backbone, loss, args, transform, dataset=dataset)


class PeriodicMatched(TwoStageConsolidationBase):
    """Periodic Rehearsal Matched to Sample Budget."""
    NAME = 'periodic_matched'

    def __init__(self, backbone, loss, args, transform, dataset=None):
        args.trigger_type = 'periodic_matched'
        super().__init__(backbone, loss, args, transform, dataset=dataset)


class PeriodicGflopMatched(TwoStageConsolidationBase):
    """Periodic Rehearsal Matched to Gross FLOP Budget."""
    NAME = 'periodic_gflop_matched'

    def __init__(self, backbone, loss, args, transform, dataset=None):
        args.trigger_type = 'periodic_gflop_matched'
        super().__init__(backbone, loss, args, transform, dataset=dataset)
