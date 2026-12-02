import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments.phase10_balance import main, training_loss


class Phase10BalanceTest(unittest.TestCase):
    def test_unmasked_weighting_is_isolated_and_timing_mass_is_equal(self):
        logits = torch.tensor([[4., -2.,2.,1.,0.,0.,0.,0.,0.,0.],
                    [4., -2.,1.,2.,0.,0.,0.,0.,0.,0.],
                    [4., -2.,2.,1.,0.,0.,0.,0.,0.,0.]])
        y, yr=torch.tensor([2,3]),torch.tensor([0])
        cur,old=F.cross_entropy(logits[:2],y),F.cross_entropy(logits[2:],yr)
        balanced=training_loss(logits,y,yr,1,"class_balanced",4)
        self.assertTrue(torch.allclose(balanced,(cur+old)/2))
        sample=training_loss(logits,y,yr,1,"unmasked_equal_exposure",4)
        self.assertTrue(torch.allclose(sample,cur+.5*old))
        legacy=training_loss(logits,y,yr,1,"legacy_masked",4)
        self.assertLess(float(legacy),float(sample))
        burst=training_loss(logits,y,yr,1,"balanced_periodic",4)
        standalone=training_loss(logits[:2],y,yr[:0],1,"balanced_periodic",4)
        self.assertTrue(torch.allclose(balanced,(burst+3*standalone)/4))

    def test_cli_counts_and_global_not_oracle(self):
        labels=torch.arange(10).repeat_interleave(12)
        imgs=torch.randint(0,256,(120,3,32,32),dtype=torch.uint8,
                           generator=torch.Generator().manual_seed(7))
        held=[list(range(12*c,12*c+2)) for c in range(10)]
        train=[i for i in range(120) if i%12>=2]
        with tempfile.TemporaryDirectory() as root, patch("experiments.phase10_balance.partitions",
                return_value=(imgs,labels,train,held)):
            s=main(["--data-dir","unused","--out",root+"/results","--device","cpu",
                "--tasks","2","--epochs","1","--steps-per-epoch","4","--window","2",
                "--batch-size","4","--replay-per-wake","2","--buffer-size","20","--probe-size","2",
                "--methods","legacy_masked","unmasked_equal_exposure","class_balanced","balanced_periodic",
                "balanced_random","balanced_old_loss","--match-probe"])
        self.assertTrue(s["complete"])
        self.assertTrue(all(s["budget_checks"].values()))
        for arm in s["arms"]:
            self.assertEqual(arm["replay_examples"],8)
            self.assertEqual(arm["wake_examples"],32)
            last=arm["tasks"][-1]
            self.assertLessEqual(arm["final_class_il_accuracy"],arm["final_task_masked_diagnostic"])
            self.assertTrue(all(sum(h)==4 for h in last["class_il_predictions_by_label_group"]))

if __name__=="__main__":
    unittest.main()
