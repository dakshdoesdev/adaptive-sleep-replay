# State-of-the-Art Literature Review, Theoretical Foundations & Mathematical Formulations

**Project:** Adaptive Sleep Replay in Continual Learning  
**Author / Synthesizer:** Subagent 5 (SOTA Literature & Related Work Synthesizer)  
**Date:** November 2026  
**Companion File:** [`papers/references.bib`](references.bib)

---

## 1. Classical Continual Learning & Experience Replay Foundations

### 1.1 The Stability-Plasticity Dilemma & Catastrophic Forgetting
In standard connectionist architectures trained via Stochastic Gradient Descent (SGD), learning across non-stationary distributions $\mathcal{D}_1, \mathcal{D}_2, \dots, \mathcal{D}_T$ triggers catastrophic forgetting (McCloskey & Cohen, 1989; French, 1999). Parameter updates $\Delta \theta_t \propto -\nabla_\theta \mathcal{L}(\mathcal{D}_t; \theta)$ optimize exclusively for task $t$, overriding orthogonal weight configurations required for earlier distributions $\mathcal{D}_{1:t-1}$. This trade-off between acquiring novel representations (plasticity) and preserving historical representations (stability) is formalized by Grossberg (1982).

### 1.2 Experience Replay (ER) & Buffer Dynamics
- **Robins (1995)**: Established that interleaving historical patterns (rehearsal) or synthetic pseudo-patterns (pseudorehearsal) with novel data streams dampens catastrophic forgetting in multi-layer perceptrons.
- **Rolnick et al. (2019) (CLEAR)**: Demonstrated that off-policy experience replay from a fixed buffer preserves previous policies in deep reinforcement learning and supervised continual learning by regularizing network updates with historical trajectories.
- **Chaudhry et al. (2019) (Tiny Episodic Memories)**: Proved that even very small replay buffers (e.g., 1–5 samples per class) managed via Reservoir Sampling (Vitter, 1985) yield significant retention when optimized with mini-batch interleaving:
  
$$\mathcal{L}_{\text{ER}}(\theta) = \mathbb{E}_{(x, y) \sim \mathcal{D}_t}[\mathcal{L}_{\text{CE}}(f_\theta(x), y)] + \mathbb{E}_{(x_m, y_m) \sim \mathcal{M}}[\mathcal{L}_{\text{CE}}(f_\theta(x_m), y_m)]$$

Where reservoir sampling guarantees that each sample seen so far across the infinite stream has equal probability $M / N_{\text{seen}}$ of residing in buffer $\mathcal{M}$ of size $M$.

---

## 2. Advanced Rehearsal Variants: MIR, DER/DER++, and ER-ACE

### 2.1 Maximally Interfered Retrieval (MIR; Aljundi et al., NeurIPS 2019)
Standard ER samples memory items uniformly at random from $\mathcal{M}$. However, many exemplars are unperturbed by the current update, while others suffer maximal negative interference.

**Mathematical Formulation:**
1. Given incoming streaming mini-batch $B_{\text{stream}} = (x, y) \sim \mathcal{D}_t$, compute a virtual parameter update:
   $$\theta_v = \theta - \alpha \nabla_\theta \mathcal{L}_{\text{CE}}(f_\theta(x), y)$$
2. Sample a random candidate subset $S_{\text{cand}} \subset \mathcal{M}$ where $|S_{\text{cand}}| = C > B_{\text{replay}}$.
3. For each candidate $(x_k, y_k) \in S_{\text{cand}}$, calculate the loss increase under the virtual step:
   $$\Delta \mathcal{L}(x_k, y_k) = \mathcal{L}_{\text{CE}}(f_{\theta_v}(x_k), y_k) - \mathcal{L}_{\text{CE}}(f_\theta(x_k), y_k)$$
4. Using a first-order Taylor expansion around $\theta$:
   $$\Delta \mathcal{L}(x_k, y_k) \approx \langle \nabla_\theta \mathcal{L}_{\text{CE}}(f_\theta(x_k), y_k), \theta_v - \theta \rangle = -\alpha \, \langle \nabla_\theta \mathcal{L}_{\text{CE}}(f_\theta(x_k), y_k), \nabla_\theta \mathcal{L}_{\text{CE}}(f_\theta(x), y) \rangle$$
5. MIR selects the top-$B$ samples maximizing $\Delta \mathcal{L}$, corresponding to the most negative gradient inner product $\langle g_k, g_{\text{stream}} \rangle < 0$.

*Monitoring / FLOP Cost:* Computing $\theta_v$ and evaluating candidate losses requires an extra virtual update and forward pass over $C$ candidates (typically $C = 2B$ or $3B$) per training step, roughly doubling the forward compute per batch.

### 2.2 Dark Experience Replay (DER & DER++; Buzzega et al., NeurIPS 2020)
Buzzega et al. demonstrated that storing unnormalized network logits $z = f_\theta(x) \in \mathbb{R}^C$ at sample storage time ("dark knowledge") regularizes the entire representational geometry without requiring task identifiers.

**Mathematical Formulation:**
- Memory buffer stores triples: $\mathcal{M} = \{(x_i, y_i, z_i)\}_{i=1}^M$.
- **DER Objective:**
  $$\mathcal{L}_{\text{DER}}(\theta) = \mathcal{L}_{\text{CE}}(f_\theta(x), y) + \beta \, \| f_\theta(x_m) - z_m \|_2^2$$
- **DER++ Objective:** Re-introduces ground-truth label cross-entropy on memory samples to align unnormalized logit scales:
  $$\mathcal{L}_{\text{DER++}}(\theta) = \mathcal{L}_{\text{CE}}(f_\theta(x), y) + \alpha \, \mathcal{L}_{\text{CE}}(f_\theta(x_m'), y_m') + \beta \, \| f_\theta(x_m) - z_m \|_2^2$$
  where $(x_m, z_m)$ and $(x_m', y_m')$ can be independent draws from $\mathcal{M}$, with hyperparameters $\alpha = 0.1$ and $\beta = 0.5$.

### 2.3 Asymmetric Cross-Entropy (ER-ACE; Caccia et al., ICLR 2021)
In class-incremental continual learning, when task $t$ introduces classes $\mathcal{Y}_t$, evaluating standard softmax cross-entropy on streaming inputs creates severe representational distortion:
$$\mathcal{L}_{\text{CE}}(f_\theta(x), y) = -\log \frac{\exp(f_y(x))}{\sum_{c \in \mathcal{Y}_{1:t}} \exp(f_c(x))}$$
The denominator sums over *all* historical classes $\mathcal{Y}_{1:t}$. Consequently, the gradient pushes down the logits $f_c(x)$ for all past classes $c \in \mathcal{Y}_{1:t-1}$ on every new training sample, causing abrupt representation change and feature drift before replay can intervene.

**Mathematical Formulation:**
ER-ACE eliminates this asymmetric penalty by masking streaming classification to active classes only:
$$\mathcal{L}_{\text{ACE}}^{\text{stream}}(\theta) = -\log \frac{\exp(f_y(x))}{\sum_{c \in \mathcal{Y}_t} \exp(f_c(x))}, \quad (x, y) \sim \mathcal{D}_t$$
Memory buffer rehearsal is unmasked across all seen classes $\mathcal{Y}_{1:t}$ to establish inter-task decision boundaries:
$$\mathcal{L}_{\text{ACE}}^{\text{buffer}}(\theta) = -\log \frac{\exp(f_{y_m}(x_m))}{\sum_{c \in \mathcal{Y}_{1:t}} \exp(f_c(x_m))}, \quad (x_m, y_m) \sim \mathcal{M}$$
Total ER-ACE Loss:
$$\mathcal{L}_{\text{ER-ACE}}(\theta) = \mathcal{L}_{\text{ACE}}^{\text{stream}}(\theta) + \mathcal{L}_{\text{ACE}}^{\text{buffer}}(\theta)$$

---

## 3. Biological Memory & Sleep Consolidation Theory

### 3.1 Complementary Learning Systems (CLS; McClelland et al., 1995)
Biological intelligence resolves catastrophic forgetting through structural modularity:
1. **Hippocampal System:** Rapid, episodic synaptic plasticity mediated by high learning rates, sparse coding (dentate gyrus), and temporary trace retention.
2. **Neocortical System:** Slow, distributed representation learning that extracts statistical invariances over long temporal horizons.

### 3.2 Sleep-Dependent Consolidation (Stickgold, 2005; Diekelmann & Born, 2010)
Cognitive neuroscience shows memory is consolidated in offline phases:
- **NREM Slow-Wave Sleep (SWS):** Characterized by slow cortical oscillations ($< 1\text{ Hz}$), thalamocortical sleep spindles ($12\text{--}15\text{ Hz}$), and hippocampal sharp-wave ripples (SWRs, $150\text{--}250\text{ Hz}$). SWRs replay waking neural firing patterns at compressed time scales ($10\times\text{--}20\times$), transferring episodic memory from the hippocampus to neocortex (active system consolidation).
- **REM Sleep:** Synaptic scaling and pruning (synaptic homeostasis hypothesis; Tononi & Cirelli, 2014) recalibrate synaptic weights, preserving representational stability.

### 3.3 Artificial Sleep Consolidation (Tadros et al., Nature Communications 2022)
Tadros et al. translated these dynamics to deep neural networks:
- Alternates awake task training with unsupervised "sleep phases".
- During sleep, the network receives low-amplitude Gaussian noise or spontaneous activations $\tilde{x} \sim \mathcal{N}(0, \sigma^2 I)$ and updates weights using local unsupervised Hebbian plasticity:
  $$\Delta W_{ij}^{\text{sleep}} = \eta_{\text{hebb}} \left( y_i y_j - \gamma W_{ij} y_j^2 \right)$$
- Spontaneous pattern reactivation recovers latent historical representations without explicit ground-truth class labels.

---

## 4. Adaptive Replay Scheduling & Event-Driven Gating

| Method | Venue / Year | Primary Mechanism | Trigger Criterion | Accounting Flaw in Literature |
|---|---|---|---|---|
| **S-TRIGGER** (Caselles-Dupré et al.) | arXiv 2019 / Neurocomputing 2022 | Change-point detection in latent states | Page-Hinkley test on VAE reconstruction error | Ignored forward encoding overhead of detector |
| **TRAF** (Kong et al.) | IJCV 2023 | Trust-Region Adaptive Frequency | Confidence margin drift on streaming batches | Evaluated only memory updates, omitted drift probe FLOPs |
| **Smart Replay** (Chen et al.) | CVPR 2026 | Budget-aware rehearsal scheduling | Sample uncertainty & prediction margin | Did not account for tracking loss variances across stream |
| **Brain-Inspired Replay** (van de Ven et al.) | Nature Comm 2020 | Generative feedback replay with internal gating | Continuous generative replay per batch | High compute cost of generative autoencoders |
| **Adaptive Memory Replay** (Smith et al.) | CVPR-W 2024 | Multi-Armed Bandit (MAB) sampling | Boltzmann exploration over historical task arms | Assumes free access to all historical task partitions |
| **Learn to Replay (L2R)** (Klasson et al.) | TMLR 2023 | Reinforcement Learning / Meta-learned scheduler | Task-level validation reward feedback | Huge meta-training and evaluation FLOP footprint |

### The Critical Gap Addressed by This Thesis
Prior adaptive replay literature uniformly claims computational efficiency based solely on **sample reduction** (i.e., fewer buffer items replayed). In real systems, **monitoring is not free**:
- Forward-only probes incur $2 \cdot \text{MACs}_{\text{forward}}$ per probed sample.
- Backward autograd gradient-conflict evaluations incur $2 \times$ the forward FLOPs plus dot-product overhead.
If an adaptive scheduler runs a heavy probe every batch, the gross FLOPs can easily exceed standard uniform ER ($655.96\text{ GFLOPs}$ vs. $645.29\text{ GFLOPs}$ on Split-MNIST), invalidating naive efficiency claims.

---

## 5. Emerging 2025–2026 Continual Learning Research

### 5.1 FOREVER (Feng et al., ACL 2026)
*Forgetting Curve-Inspired Memory Replay for Language Model Continual Learning* (arXiv:2601.03938).
- **Core Innovation:** Identifies that physical iteration steps $t \in \mathbb{N}$ do not reflect actual representation change, because optimizer updates vary drastically in magnitude across batches and tasks.
- **Model Time Formulation:** Defines model time $\tau(t)$ as the cumulative parameter update distance:
  $$\tau(t) = \sum_{k=1}^t \|\Delta \theta_k\|_2 = \sum_{k=1}^t \|\theta_k - \theta_{k-1}\|_2$$
- **Replay Scheduling:** Schedules replay bursts when the elapsed model time $\Delta \tau = \tau(t) - \tau(t_{\text{last\_replay}})$ exceeds an Ebbinghaus retention threshold:
  $$\mathcal{R}(\Delta \tau) = \exp\left(-\frac{\Delta \tau}{S}\right) < \tau_{\text{thresh}}$$
- **Zero Monitoring FLOPs:** Because $\|\Delta \theta_k\|_2$ is calculated directly from the optimizer update vector during standard backward passes, **FOREVER introduces 0 additional forward or backward FLOPs**, providing a principled theoretical baseline for zero-overhead scheduling.

### 5.2 CPLUS (Cho et al., arXiv:2609.32771, 2026)
*Continual Learning via Self-Probe Gradients* (Cached Logit Micro-Probe Drift).
- **Core Innovation:** Rather than replaying entire buffers, CPLUS caches logits $z_p = f_{\theta_{\text{ref}}}(x_p)$ on a tiny set of micro-probes ($1\text{--}2$ samples per class).
- **Self-Probe Gradient Projection:** When evaluating streaming batch gradient $g_{\text{stream}}$, CPLUS checks gradient conflict against micro-probe gradient $g_{\text{probe}} = \nabla_\theta \|f_\theta(x_p) - z_p\|_2^2$. If $\langle g_{\text{stream}}, g_{\text{probe}} \rangle < 0$, it projects out the interfering component:
  $$\tilde{g} = g_{\text{stream}} - \frac{\langle g_{\text{stream}}, g_{\text{probe}} \rangle}{\|g_{\text{probe}}\|^2} g_{\text{probe}}$$
- By restricting probe passes to micro-batches, CPLUS bounds monitoring overhead while actively suppressing catastrophic gradient interference.

### 5.3 CAMR (Yang et al. / Meng et al., arXiv:2610.36734, 2026)
*Compatibility-Aware Memory Replay for Continual Learning in Large Language Models*.
- **Core Innovation:** Replaces blind uniform replay with an online tripartite gating policy that evaluates representation compatibility $\Gamma(x, x_m)$:
  $$\Gamma(x, x_m) = \frac{\phi(x)^\top \phi(x_m)}{\|\phi(x)\| \|\phi(x_m)\|}$$
- **Tripartite Actions:**
  1. $\mathtt{Add}$: For low compatibility novel samples, train streaming sample alongside general buffer replay.
  2. $\mathtt{Merge}$: For high compatibility samples, trigger joint consolidation of related historical exemplars.
  3. $\mathtt{Ignore}$: If incoming sample is already well-represented in the current parameter manifold, skip streaming parameter updates entirely, conserving FLOP budget.

---

## 6. Sparse Mixture-of-Experts (MoE) & Router Collapse

### 6.1 Sparsely-Gated MoE Architectures
- **Shazeer et al. (ICLR 2017)**: Introduced conditionally activated Mixture-of-Experts layers where input $x$ is dispatched to a sparse top-$k$ subset among $N$ feed-forward expert networks $\{E_i\}_{i=1}^N$:
  $$y = \sum_{i=1}^N G(x)_i \, E_i(x)$$
  where the gating router is parameterized by weights $W_g$:
  $$H(x)_i = (x W_g)_i + \epsilon, \quad \epsilon \sim \mathcal{N}\left(0, \text{Softplus}\left((x W_{\text{noise}})_i\right)\right)$$
  $$G(x) = \text{Softmax}\left(\text{KeepTopK}(H(x), k)\right)$$
- **Switch Transformers (Fedus et al., JMLR 2022)**: Simplified routing to top-1 ($k=1$), scaling capacity to trillions of parameters while bounding compute, stabilized by an auxiliary load-balancing loss:
  $$\mathcal{L}_{\text{balance}} = \alpha \cdot N \sum_{i=1}^N f_i \cdot P_i$$
  where $f_i = \frac{1}{|B|} \sum_{x \in B} \mathbb{I}\{\arg\max G(x) = i\}$ is the fraction of tokens routed to expert $i$, and $P_i = \frac{1}{|B|} \sum_{x \in B} G(x)_i$ is the average routing probability.

### 6.2 The Anatomy of Router Collapse Under Sequential Task Shifts
In a continual learning setting, the sequential arrival of disjoint tasks $\mathcal{T}_1 \to \mathcal{T}_2 \to \dots \to \mathcal{T}_T$ induces an acute pathology termed **Router Collapse**:

```
Task T_1 Distribution ──────► Router G(x) ──────► Experts {E_1, E_2, ..., E_N} balanced
                                   │
      Sequential Task Shift        ▼  (Sudden distribution change P(x|T_2) != P(x|T_1))
Task T_2 Distribution ──────► [ Router Entropy Collapse ]
                                   │
                                   ├──► Expert E_j* captures novel tokens (random margin)
                                   ├──► Positive feedback loop: E_j* receives 100% of gradients
                                   ├──► Experts {E_i | i != j*} suffer Gradient Starvation
                                   └──► Historical routing paths overwritten:
                                        Catastrophic Forgetting of T_1 Expert Specialization!
```

**Mathematical Derivation of Router Collapse:**
1. Let $G_\omega(x) = \text{Softmax}(W_g x)$ be the routing distribution. The entropy of the routing allocation across $N$ experts is:
   $$\mathcal{H}(G_\omega(x)) = -\sum_{i=1}^N P(e_i \mid x) \log P(e_i \mid x)$$
2. When task $t+1$ arrives, input representations shift to a novel domain $\mathcal{X}_{t+1}$. Due to initialization bias, expert $j^*$ produces the highest logit:
   $$j^* = \arg\max_j (W_g x)_j$$
3. Because top-$k$ routing dispatches only to the top experts, only expert $j^*$ participates in the forward pass.
4. **Gradient Starvation:** The gradient of the task loss $\mathcal{L}$ with respect to unselected expert parameters $\theta_i$ ($i \neq j^*$) is identically zero:
   $$\nabla_{\theta_i} \mathcal{L} = 0, \quad \forall i \neq j^*$$
5. **Self-Reinforcing Monopoly:** Expert $j^*$ adapts rapidly to task $t+1$, increasing its output magnitude and router affinity. Consequently, for all $x \in \mathcal{D}_{t+1}$:
   $$P(e_{j^*} \mid x) \to 1 \implies \mathcal{H}(G_\omega(x)) \to 0$$
6. **Catastrophic Router Forgetting:** Router weights $W_g$ are updated via gradient:
   $$\nabla_{W_g} \mathcal{L} = \sum_{i=1}^N \frac{\partial \mathcal{L}}{\partial G_i} \nabla_{W_g} G_i$$
   Without historical rehearsal, $W_g$ overwrites the decision boundaries that previously routed task $t$ tokens to expert $E_t$. When evaluated on historical tasks $\mathcal{D}_{1:t}$, the router incorrectly directs tokens to the collapsed expert $E_{j^*}$, destroying task modularity.

### 6.3 Connecting MoE Continual Learning to Adaptive Sleep Replay
This structural failure demonstrates why adaptive sleep replay and gated consolidation are critical for modular architectures:
- **Two-Stage ACE Wake Masking:** Prevents novel task streaming batches from driving the router logits of historical expert paths to zero.
- **Sleep Consolidation Bursts:** Replaying historical tokens during offline bursts reactivates dormant experts $E_{1:t}$, restoring non-zero gradients $\nabla_{\theta_i} \mathcal{L}_{\text{cons}} \neq 0$ and preserving routing entropy $\mathcal{H}(G_\omega) > \epsilon$.
- **Dark Knowledge Alignment:** Distilling cached router probabilities $z_{\text{router}}$ prevents the gating network from catastrophically re-allocating expert assignments.

---

## 7. Comparative Methodological & Compute Matrix

| Method | Core Objective Function | Memory Stored | Replay Timing | Forward Checks | Backward Checks | Monitoring Overhead |
|---|---|---|---|---|---|---|
| **Sequential FT** | $\mathcal{L}_{\text{CE}}(f(x), y)$ | None | None | 0 | 0 | 0 GFLOPs |
| **Uniform ER** | $\mathcal{L}_{\text{CE}}(f(x), y) + \mathcal{L}_{\text{CE}}(f(x_m), y_m)$ | $(x, y)$ | Every batch | 0 | 0 | 0 GFLOPs (pure train) |
| **DER++** | $\mathcal{L}_{\text{CE}}(f(x), y) + \alpha \mathcal{L}_{\text{CE}}(x_m') + \beta \|f(x_m) - z_m\|_2^2$ | $(x, y, z)$ | Every batch | 0 | 0 | Logit cache I/O |
| **ER-ACE** | $\mathcal{L}_{\text{ACE}}^{\text{stream}}(x, y) + \mathcal{L}_{\text{ACE}}^{\text{buffer}}(x_m, y_m)$ | $(x, y)$ | Every batch | 0 | 0 | Masking only |
| **MIR** | Uniform ER on $\arg\max_k \Delta \mathcal{L}(x_k)$ | $(x, y)$ | Every batch | $C$ virtual passes | 1 virtual autograd | Heavy per-step overhead |
| **TRAF** | Confidence-adjusted intra-process updates | $(x, y, z)$ | Dynamic frequency | 1 stream confidence | 0 | Lightweight probe |
| **FOREVER** | Ebbinghaus schedule $\mathcal{R}(\Delta \tau)$ | $(x, y)$ | Model time $\Delta \tau$ | 0 | 0 | **0 GFLOPs** (optimizer norm) |
| **CPLUS** | Gradient projection $\tilde{g} = g_{\text{stream}} - \text{proj}(g_{\text{probe}})$ | $(x_p, z_p)$ micro | Every batch | Micro-probe forward | Micro-probe autograd | Bounded micro-FLOPs |
| **Two-Stage Gated (Ours)** | Wake step + gated sleep bursts with flat-loss exit | $(x, y)$ | Event-driven ($K_{\text{check}}$) | $B_{\text{probe}}$ on buffer | Representational autograd | Measured: $40.84\text{ GFLOPs}$ |
| **Two-Stage ACE (Ours)** | Asymmetric wake masking + gated sleep bursts | $(x, y)$ | Event-driven ($K_{\text{check}}$) | $B_{\text{probe}}$ on buffer | Pruned autograd + momentum flush | **Pareto optimal ($624\text{ GFLOPs}$)** |
