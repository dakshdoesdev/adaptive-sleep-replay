# Kaggle attempt 1: dataset setup failure

The private Kaggle notebook version 1 passed all 14 tests and verified source
commit 440eba5, but the initial CIFAR-10 download terminated at approximately
118 MB of 170 MB. torchvision rejected its integrity check before any real-data
training. The run is FAILED and must not be included in accuracy or signal metrics.

The command, failed summary, and verified source revision are preserved here.
The original failure and notebook output remain in Kaggle run 374402925:
https://www.kaggle.com/code/duxdoestech/kaggle-phase09a-forgetting-prediction

A later notebook bootstrap uses a Kaggle-hosted copy and retains torchvision's
canonical archive and extracted-file checksum checks. The experiment implementation
and held-out split protocol are unchanged.
