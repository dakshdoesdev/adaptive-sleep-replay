import json
from pathlib import Path
import tempfile
import unittest

import torch

from experiments.sleep_displacement import displacement_features, head_vector, main
from experiments.sleep_displacement_gate import ARM_KEYS, evaluate, rank_gate
from experiments.sleep_drift_features import main as drift_main


class DisplacementTest(unittest.TestCase):
    def test_actual_weights_and_bias_not_gradient_proxy(self):
        model=torch.nn.Linear(2,1)
        opt=torch.optim.SGD(model.parameters(),lr=.2,momentum=.8,weight_decay=.1)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.,2.]]))
            model.bias.fill_(.5)
        start=head_vector(model)
        p=start.new_zeros(())
        for t in range(2):
            opt.zero_grad()
            before=head_vector(model)
            model(torch.tensor([[1.,2.]])).square().sum().backward()
            raw_grad=torch.cat([param.grad.flatten() for param in model.parameters()])
            opt.step()
            after=head_vector(model)
            self.assertFalse(torch.allclose(after-before,-.2*raw_grad))
            p+=torch.linalg.vector_norm(after-before)
        self.assertTrue(torch.equal(start,torch.tensor([1.,2.,.5])))
        f=displacement_features(start,after,start,p,1,8,1,10,-1)
        self.assertAlmostEqual(f["relative_head_displacement"],
            float(torch.linalg.vector_norm(after-start)/torch.linalg.vector_norm(start)))
        self.assertAlmostEqual(f["relative_wake_path"],float(p/torch.linalg.vector_norm(start)))
        self.assertEqual(f["wake_since_replay"],10)
        self.assertEqual(f["no_replay_yet_global"],1)

    def test_anchor_censors_old_history_but_preserves_wake_path(self):
        task0=torch.tensor([1.,0.])
        anchor=torch.tensor([3.,0.])
        current=torch.tensor([3.,2.])
        f=displacement_features(anchor,current,task0,torch.tensor(5.),4,16,2,20,18)
        self.assertAlmostEqual(f["relative_head_displacement"],2/3)
        self.assertEqual(f["relative_wake_path"],5.)
        self.assertEqual(f["wake_since_replay"],2)
        self.assertEqual(f["no_replay_yet_global"],0)

    def test_drift_and_displacement_pair_labels_identical(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"new",Path(d)/"old"
            common=["--device","cpu","--synthetic","--arch","mlp","--tasks","3","--steps-per-task","12",
                    "--batch-size","8","--candidate-every","2","--checkpoints","2","--horizon","2",
                    "--delay","1","--quota","3","--buffer-size","80","--replay-size","8","--outcome-n","3"]
            newer=main(common+["--out",str(a)])
            older=drift_main(common+["--probe-n","2","--out",str(b)])
            self.assertEqual(newer["partition_sha256"],older["partition_sha256"])
            self.assertEqual(newer["checkpoints_precomputed"],older["checkpoints_precomputed"])
            def read(path):
                return [json.loads(x) for x in (path/"records.jsonl").read_text().splitlines()]
            for x,y in zip(read(a),read(b)):
                self.assertEqual(x["replay_sha256"],y["replay_sha256"])
                self.assertEqual(x["effect"],y["effect"])
                for key in ARM_KEYS["clock"]:
                    self.assertEqual(x["features"][key],y["features"][key])
                self.assertGreaterEqual(x["features"]["relative_wake_path"],0)
            self.assertEqual(newer["counts"]["probe_calls"],0)
            self.assertEqual(newer["counts"]["wake_displacement_updates"],36)
            self.assertEqual(newer["counts"]["anchor_resets"],6)
            self.assertEqual(newer["instrumentation"]["extra_image_memory_slots"],0)

    def test_fixed_gate_and_disjoint_folds(self):
        yes=rank_gate([.2,.1,.1,-.1],[.3,.2,.2,-.1])
        self.assertTrue(yes["advance"])
        self.assertFalse(rank_gate([.1,.1,0.,0.],[.3,.2,.2,.1])["advance"])
        self.assertFalse(rank_gate([None,.2,.2,.2],[None,.3,.4,.5])["advance"])
        data={}
        for s in (48,49,50,51):
            data[s]=[{"seed":s,"features":{"progress":i/6,"task_stage":i%2,
                         "wake_since_replay":i%3,"no_replay_yet_global":False,
                         "relative_head_displacement":i/6,"relative_wake_path":i*.04},
                      "effect":{"endpoint":{"net":i/5-1}}} for i in range(7)]
        result=evaluate(data)
        for s in data:
            row=result["folds"][str(s)]
            self.assertEqual(set([s,row["calibration"],*row["fit"]]),set(data))
            self.assertTrue(all(r["early_calls"]==0 and r["calibration_offset"] is None
                                for r in row["scorers"].values()))

if __name__=="__main__":
    unittest.main()
