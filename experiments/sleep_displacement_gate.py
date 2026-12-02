"""Frozen whole-seed rank screen for actual classifier displacement (development)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

from .forgetting_prediction import score_metrics
from .sleep_risk_gate import POSITION, conformal_offset, fit_ridge, labels, predict

ARM_KEYS = {
    "clock": POSITION,
    "clock_plus_displacement": (*POSITION, "relative_head_displacement", "relative_wake_path"),
}
SEEDS = (48, 49, 50, 51)
FROZEN = {"synthetic":False, "device":"cuda", "arch":"resnet18", "tasks":5,
          "steps_per_task":64,"batch_size":64,"candidate_every":4,"checkpoints":6,
          "horizon":8,"delay":4,"quota":12,"buffer_size":500,"replay_size":32,
          "outcome_n":16,"lr":.03,"utility_penalty":1.}

def rank_gate(deltas, augmented):
    defined = len(deltas)==4 and all(x is not None for x in (*deltas,*augmented))
    mean_delta = statistics.fmean(deltas) if defined else None
    mean_augmented = statistics.fmean(augmented) if defined else None
    positive = sum(x is not None and x > 0 for x in deltas)
    return {"advance":bool(defined and mean_delta >= .05 and positive >= 3 and mean_augmented > 0),
            "paired_delta_spearman_mean":mean_delta,"positive_seeds":positive,
            "augmented_spearman_mean":mean_augmented,
            "criterion":"mean paired Δρ≥0.05, positive Δρ on ≥3/4 seeds, augmented mean ρ>0; defined on every fold"}


def evaluate(trajectories):
    seeds = sorted(trajectories)
    if len(seeds)!=4:
        raise ValueError("requires four distinct whole-seed trajectories")
    for s in seeds:
        rows=trajectories[s]
        if not rows or any(r["seed"]!=s for r in rows):
            raise ValueError("trajectory metadata and rows mismatch")
    folds, deltas, augmented = {}, [], []
    for i,test_seed in enumerate(seeds):
        calib_seed=seeds[(i+1)%4]
        fit_seeds=[s for s in seeds if s not in (test_seed,calib_seed)]
        train=[r for s in fit_seeds for r in trajectories[s]]
        calib,test=trajectories[calib_seed],trajectories[test_seed]
        actual=labels(test)
        row={"fit":fit_seeds,"calibration":calib_seed,"test":test_seed,
             "opportunities":len(test),"positive_net":int((actual>0).sum()),"scorers":{}}
        for name,keys in ARM_KEYS.items():
            fitted=fit_ridge(train,keys,1.)
            score=predict(test,keys,fitted)
            overestimate=float(np.max(predict(calib,keys,fitted)-labels(calib)))
            offset=conformal_offset([overestimate],.1)
            if offset is not None:
                raise RuntimeError("unexpected finite offset from one calibration seed")
            row["scorers"][name]={"rank":score_metrics(score,actual,0.),
                "mae":float(np.mean(np.abs(actual-score))),"fitted":fitted,
                "calibration_seed_max_overestimate":overestimate,
                "calibration_offset":None,"early_calls":0}
        baseline, candidate=(row["scorers"][a]["rank"]["spearman"] for a in ARM_KEYS)
        change=candidate-baseline if baseline is not None and candidate is not None else None
        row["paired_delta_spearman"]=change
        deltas.append(change)
        augmented.append(candidate)
        folds[str(test_seed)]=row
    return {"protocol":"phase11-frozen-head-displacement-screen-v1","keys":ARM_KEYS,
            "ridge_l2":1.,"alpha":.1,"folds":folds,"primary_ranking_gate":rank_gate(deltas,augmented),
            "default_policy":"all delay; one calibration seed gives no finite risk offset",
            "scope":"Development screening on fixed periodic trajectories; neither deployed policy nor official test."}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records",nargs=4,type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--allow-smoke",action="store_true")
    args=p.parse_args(argv)
    groups,signatures={},[]
    for path in args.records:
        s=json.loads(path.with_name("summary.json").read_text())
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        seed=s["seed"]
        c={k:v for k,v in s["config"].items() if k!="seed"}
        if (seed in groups or s["status"]!="COMPLETE" or s["official_test_loaded"]
            or s["protocol"]!="phase11-head-displacement-timing-v1"
            or len(rows)!=s["counts"]["pairs"]):
            p.error("invalid or duplicate record input")
        if not args.allow_smoke and (seed not in SEEDS or s["smoke_only"] or c!=FROZEN or len(rows)!=24):
            p.error("input differs from frozen development protocol")
        if sorted((r["task"],r["task_step"]) for r in rows)!=sorted(
                (int(t),i) for t,indices in s["checkpoints_precomputed"].items() for i in indices):
            p.error("recorded checkpoints differ from the frozen opportunity list")
        groups[seed]=rows
        signatures.append((s["source_sha256"],s["partition_sha256"],s["training_indices_sha256"],c))
    if any(x != signatures[0] for x in signatures[1:]):
        p.error("source or non-seed experiment provenance differs")
    report=evaluate(groups)
    report["smoke_only"]=args.allow_smoke
    report["sources_sha256"]=signatures[0][0]
    report["evaluator_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.out.open("x") as file:
        json.dump(report,file,indent=2,allow_nan=False)
    return report


if __name__=="__main__":
    main()
