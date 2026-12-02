import ast
import base64
from argparse import Namespace
from collections import Counter
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.phase10_training import BalancedMemory, Preprocess, main, make_schedules, slots_and_draws
from scripts.build_phase10_kaggle import FILES


class Phase10(unittest.TestCase):
    def test_joint_exposure_matches_chronological_exactly(self):
        labels=np.arange(10).repeat(24)
        a=Namespace(tasks=5,batch_size=8,steps_per_epoch=4,window=4,epochs=2,seed=42)
        tasks, joint=make_schedules(a, labels, list(range(240)))
        self.assertEqual(Counter(joint.ravel()),Counter(np.concatenate(tasks).ravel()))
        self.assertTrue(all(np.all(labels[tasks[t]]//2==t) for t in range(a.tasks)))

    def test_replay_sampling_reservoirs_and_repeat_protection(self):
        mem=BalancedMemory(20,7)
        seen=set()
        x=torch.arange(12)[:,None,None,None].expand(12,3,2,2).to(torch.uint8).contiguous()
        y=torch.arange(12)//4
        mem.admit(range(12), x, y, seen)
        self.assertEqual(mem.size(),6)
        self.assertEqual(mem.seen[:3],[4,4,4])
        mem.admit(range(12), x+10, y, seen)
        self.assertEqual(mem.seen[:3],[4,4,4])
        a,b=mem.draw(12,1,3,"cpu")
        self.assertEqual(Counter(b.tolist()),Counter({0:6,1:6}))
        self.assertTrue((a<8).all())
        aa,bb=mem.draw(12,1,3,"cpu")
        self.assertTrue(torch.equal(a,aa) and torch.equal(b,bb))

    def test_window_reproducibility_and_augmentation(self):
        windows=slots_and_draws(12,4,42,1)
        self.assertEqual(windows,slots_and_draws(12,4,42,1))
        self.assertTrue(all(x//4==i and y//4==i for i,(x,y) in enumerate(windows)))
        pre=Preprocess(torch.device("cpu"), 42, True)
        batch=(torch.arange(2*3*32*32)%256).to(torch.uint8).reshape(2,3,32,32)
        before=batch.clone()
        a=pre(batch, train=True, generator=torch.Generator().manual_seed(55))
        b=pre(batch, train=True, generator=torch.Generator().manual_seed(55))
        self.assertTrue(torch.equal(a,b))
        self.assertFalse(torch.equal(a,pre(batch)))
        self.assertTrue(torch.equal(before,batch))

    def test_actual_cpu_entrypoint_all_controls(self):
        labels=torch.arange(10).repeat_interleave(12)
        imgs=torch.randint(0,256,(120,3,32,32),dtype=torch.uint8,
                           generator=torch.Generator().manual_seed(7))
        held=[list(range(12*c,12*c+2)) for c in range(10)]
        train=[i for i in range(120) if i%12>=2]
        with tempfile.TemporaryDirectory() as root, patch("experiments.phase10_training.partitions",
                return_value=(imgs,labels,train,held)):
            s=main(["--data-dir","unused","--out",root+"/results","--device","cpu",
                "--tasks","2","--epochs","1","--steps-per-epoch","4","--window","2",
                "--batch-size","4","--replay-per-wake","2","--buffer-size","20","--probe-size","2",
                "--methods","joint","er_ace","periodic","random","old_loss","--match-probe"])
        self.assertTrue(s["complete"])
        self.assertFalse(s["official_test_loaded"])
        self.assertTrue(all(s["budget_checks"].values()))
        self.assertEqual([a["replay_examples"] for a in s["arms"]],[0,8,8,8,8])
        self.assertEqual([a["replay_steps"] for a in s["arms"]],[0,4,2,2,2])
        self.assertEqual([a["monitor_calls"] for a in s["arms"]],[0,0,4,4,4])

    def test_notebook_source_bytes_match(self):
        nb=json.loads(Path("notebooks/kaggle_phase10_training.ipynb").read_text())
        for i,c in enumerate(nb["cells"]):
            if c["cell_type"]=="code":
                compile("".join(c["source"]),f"cell{i}","exec")
        line=next(l for l in nb["cells"][1]["source"] if l.startswith("SOURCE = "))
        mapping=ast.literal_eval(line.split("=",1)[1].strip())
        self.assertEqual(set(mapping),set(FILES))
        for p,val in mapping.items():
            self.assertEqual(gzip.decompress(base64.b64decode(val)),Path(p).read_bytes())

if __name__=="__main__":
    unittest.main()
