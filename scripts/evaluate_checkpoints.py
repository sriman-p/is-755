#!/usr/bin/env python3
"""Recompute test measurements from validation-selected saved checkpoints.

No training or selection occurs here. Use this after a reporting-only correction,
or to combine a separately run control with the same frozen dataset.
"""
import argparse
import json
from pathlib import Path
import sys
import hashlib
import torch
import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_experiments import load_data, MotionDataset, evaluate, build_model, aggregate, paired_bootstrap, write_csv

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--results",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    arrays=load_data(a.data)
    test=np.flatnonzero(arrays["split"]=="test")
    if not len(test):
        if set(arrays["split"])!={"fixture"}:raise ValueError("Need test or explicit fixture partition")
        test=np.arange(len(arrays["split"]))
    loader=DataLoader(MotionDataset(arrays,test),batch_size=64,shuffle=False)
    rows=[];runs=[]
    rows+=evaluate(None,loader,arrays,"cpu","cv",0)
    rows+=evaluate(None,loader,arrays,"cpu","ca",0)
    digest=hashlib.sha256(a.data.read_bytes()).hexdigest()
    for path in sorted((a.results/"checkpoints").glob("*.pt")):
        saved=torch.load(path,map_location="cpu",weights_only=True)
        if saved["data_sha256"]!=digest:raise ValueError(f"Checkpoint data mismatch: {path}")
        model=build_model(saved["model"],hidden=saved["hidden"],modes=saved["modes"])
        model.load_state_dict(saved["state_dict"])
        rows+=evaluate(model,loader,arrays,"cpu",saved["model"],saved["seed"])
        runs.append({"model":saved["model"],"seed":saved["seed"],"parameters":sum(v.numel() for v in model.parameters()),"selected_epoch":saved["epoch"],"validation_score":saved["validation_score"],"checkpoint":str(path)})
    summary_path=a.results/"summary.json"
    prior=json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary={"by_seed_gap":aggregate(rows,["model","seed","gap_seconds"]),"by_gap":aggregate(rows,["model","gap_seconds"]),"by_motion":aggregate(rows,["model","gap_seconds","motion"]),"by_density":aggregate(rows,["model","gap_seconds","density"]),"primary_paired_contrast":paired_bootstrap(rows),"runs":runs,"scope":"Synthetic engineering experiment" if str(arrays["scenario_ids"][0]).startswith("synthetic-") else "Inspect dataset manifest; fixtures have no trainable models","elapsed_seconds":prior.get("elapsed_seconds"),"reevaluated_from_checkpoints":True,"data_sha256":digest}
    write_csv(a.results/"predictions.csv",rows)
    write_csv(a.results/"metrics.csv",summary["by_seed_gap"])
    summary_path.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"runs":len(runs),"rows":len(rows),"primary":summary["primary_paired_contrast"]},indent=2))

if __name__=="__main__":main()
