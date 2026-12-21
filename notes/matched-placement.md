# Matched placement development pilot, frozen before training

One independent paired trajectory (seed 71). Windows are repeated measures.
Use Phase 10 train-only development partitions and schedule, five class pairs,
six epochs of 72 full wake batches per task, ResNet-18, capacity 500 (50/class).
Four wake batches of 128 per window. After task one, pre-draw 128 old examples
from the start snapshot, split into four batches of 32. Compare WRWRWRWR
with WWWWRRRR. Both use separate ten-logit mean label CE updates throughout,
FP32, Nesterov SGD .9, decay .0005, Phase 12 midpoint window LR with peak
.008 and warmup 32 (conservative for separate updates). No common suffix.
Shared crop/flip tensors and IDs. Admit unique wake IDs after each window.
Each arm must complete 2160 W and 1728 R steps with identical ordered streams,
initialization and rates. Reject any mismatch or nonfinite loss/gradient.
Smoke seed 971 runs two tasks, two windows each at full batch size, 12 held
per class. Require successful checks and peak allocated below 3.5 GiB.

Primary grouped minus alternating final unmasked development accuracy in
percentage points. Report each task's last equal-dose window, including mean
old and newest accuracy. Descriptive follow-up flag only if final gain >=1
point and neither old nor newest drops >1 point. Otherwise no advancement.
No inferential, novelty or superiority claim. No official test.
