# ASR literature matrix · first verified pass
| Work / status | What it establishes | What ASR must distinguish |
|---|---|---|
| [FOREVER, ACL 2026](https://aclanthology.org/2026.acl-long.1144/) | Trainable-parameter path length τ=Σ‖Δθ‖, reset per task; model days based on first 24 steps and spaced thresholds. Also uses a distinct update-intensity regularizer. | Displacement is prior art. Compare actual applied classifier movement against a step clock without adding the regularizer; use matched-dose timing labels. |
| [Smart Replay, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Smart_Replay_Adaptive_Scheduling_of_Memory_Rehearsal_for_Computational_Resource-Aware_CVPR_2026_paper.pdf) | Adaptively assigns the rehearsal fraction of a fixed-size mixed batch using recent gradient norms and alignment. | Reallocating processed examples is not moving a fixed, independently matched replay update. Compare resource costs expressly. |
| [GSA, CVPR 2023](https://arxiv.org/html/2305.14657#S5) | Separates within-group and cross-group classification and gradient-reweights the loss. | Neither group decomposition nor gradient reweighting is an ASR novelty claim. |
| [Fork Ledger, 2026 preprint](https://arxiv.org/html/2609.10954v1) | At preselected checkpoints forks world-model update vs hold under common randomness; distinguishes rank signal from policy utility. | Both ASR arms replay; estimate placement at identical replay dose and run an actual policy separately. |
| [Sweeney, ICML 2026](https://proceedings.mlr.press/v306/sweeney26a.html) | Local gradient update ordering has a Lie-bracket/commutator term. | The second-order identity is prior art; separately test finite timing effects and optimizer/normalizer state. |
| [Dziatkovskii, preregistered 2026 preprint](https://doi.org/10.5281/zenodo.23268660) | Old-loss threshold advantages on digits depended on control schedule. | Include same per-task quota and randomly placed replay, not just a loose uniform comparator. |

Next passes: MIR/k-FPF, stronger published accuracy baselines, bounded control
and change detection, biological consolidation only as an explicitly limited
analogy, and actual reproduction configs versus ASR's protocol.
