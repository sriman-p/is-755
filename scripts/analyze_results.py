#!/usr/bin/env python3
"""Make figures and diagnostic artifacts from saved, measured experiment outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from is755_motion.models import build_model, constant_velocity, training_loss

LABELS={"cv":"Constant velocity", "ca":"Constant acceleration", "target_gru":"Target GRU", "target_map_gru":"Target GRU + map", "equal_gru":"Equal weights", "distance_gru":"Distance weights", "learned_gru":"Learned weights", "transformer":"Transformer hybrid", "scene_attention":"Scene attention"}
COLORS=["#778899", "#ad6b39", "#9b7cc6", "#444481", "#78ad9e", "#3294b8", "#cf4e65", "#2f536d", "#dc930b"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("artifacts/synthetic"))
    parser.add_argument("--data",type=Path,default=Path("data/processed/synthetic.npz"))
    parser.add_argument("--output",type=Path,default=Path("output/figures"))
    parser.add_argument("--scope",choices=["synthetic","real"],default="synthetic")
    parser.add_argument("--example-model",default="scene_attention")
    args=parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":180})
    rows=pd.read_csv(args.results/"predictions.csv")
    metrics=["gap_end_error","ade_top1","fde_top1","minade6","minfde6"]
    seed_means=rows.groupby(["model","seed","gap_seconds"])[metrics].mean().reset_index()
    tables=seed_means.groupby(["model","gap_seconds"])[metrics].agg(["mean","std"])
    tables.to_csv(args.results/"table_mean_sd.csv")
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for (model,label),color in zip(LABELS.items(),COLORS):
        sub=seed_means[seed_means.model==model]
        if not len(sub):continue
        for ax,metric in zip(axs,["gap_end_error","ade_top1"]):
            s=sub.groupby("gap_seconds")[metric].agg(["mean","std"])
            if metric.startswith("gap_"): s=s[s.index>0]
            ax.errorbar(s.index,s["mean"],yerr=s["std"].fillna(0),label=label,color=color,marker="o",capsize=3,lw=1.5)
            ax.set_xlabel("Missing target observations (s)")
            ax.set_ylabel("Mean position error (m)" if metric.startswith("gap_") else "Highest-probability forecast ADE (m)")
            ax.grid(alpha=.15)
    axs[0].legend(fontsize=8,loc="upper left")
    scope_title="Synthetic engineering experiment" if args.scope=="synthetic" else "Registered WOMD source-record pilot"
    fig.suptitle(scope_title+": means across three training seeds",fontsize=12)
    fig.savefig(args.output/f"{args.scope}_comparison.png");plt.close(fig)
    train=pd.read_csv(args.results/"training.csv")
    fig,ax=plt.subplots(figsize=(8,3.5),layout="constrained")
    for (model,label),color in zip(LABELS.items(),COLORS):
        sub=train[train.model==model]
        if len(sub):
            s=sub.groupby("epoch")["val_score"].mean()
            ax.plot(s.index,s.values,label=label,color=color)
    ax.set(xlabel="Training epoch",ylabel="Validation selection score (m)",title="Validation ADE + gap-end error; test data never selects checkpoints")
    ax.legend(fontsize=8,ncol=3);ax.grid(alpha=.15)
    fig.savefig(args.output/f"{args.scope}_training_curve.png");plt.close(fig)

    with np.load(args.data,allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
    candidates=rows[(rows.model=="cv")&(rows.gap_seconds==1)]
    # A predeclared baseline failure selection avoids selecting by model gains.
    chosen=int(candidates.sort_values("ade_top1",ascending=False).iloc[0].row_index)
    keys=["target","target_valid","neighbors","neighbors_valid","maps","map_valid","gap_steps","anchor_velocity","relative_times"]
    def batch_for(indices):
        return {k:torch.as_tensor(arrays[k][indices]).float() for k in keys if k in arrays}
    b=batch_for([chosen])
    ckpt=torch.load(args.results/"checkpoints"/f"{args.example_model}_seed0.pt",map_location="cpu",weights_only=True)
    model=build_model(args.example_model,hidden=ckpt["hidden"]);model.load_state_dict(ckpt["state_dict"]);model.eval()
    with torch.no_grad():
        out=model(b)
        cv=constant_velocity(b)
        absent={k:v.clone() for k,v in b.items()}
        absent["neighbors"].zero_();absent["neighbors_valid"].zero_()
        removed=model(absent)
    top=int(out["logits"].argmax(-1)[0]); pred=out["trajectories"][0].numpy()
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    observed=arrays["target"][chosen,arrays["target_valid"][chosen],:2]
    truth_gap=arrays["reconstruction"][chosen,:10]
    future=arrays["future"][chosen]
    axs[0].plot(observed[:,0],observed[:,1],"k-",lw=2,label="Observed target")
    axs[0].plot(truth_gap[:,0],truth_gap[:,1],"k--",label="Hidden target truth")
    gap_pred=out["reconstruction"][0,:10].numpy()
    axs[0].plot(gap_pred[:,0],gap_pred[:,1],color="#dc930b",ls="--",label="Reconstructed positions")
    axs[0].plot(future[:,0],future[:,1],color="#333333",lw=2,label="Future truth")
    for k in range(6):
        axs[0].plot(pred[k,:,0],pred[k,:,1],color="#cf4e65",alpha=1 if k==top else .15,lw=2 if k==top else 1,label=LABELS[args.example_model]+", top path" if k==top else None)
    cp=cv["trajectories"][0,0].numpy();axs[0].plot(cp[:,0],cp[:,1],color="#3294b8",label="Constant velocity")
    axs[0].set(xlabel="Local x (m)",ylabel="Local y (m)",title="Largest CV error at 1 s gap, selected without learned scores")
    axs[0].axis("equal");axs[0].legend(fontsize=8)
    weights=out["attention"][0,31:41].numpy().T
    im=axs[1].imshow(weights,aspect="auto",vmin=0,vmax=1,cmap="Blues",extent=[.05,1.05,8.5,.5])
    axs[1].set(xlabel="Time since last target observation (s)",ylabel="Frozen neighbor slot",title="Conditional neighbor-token attention during the gap")
    fig.colorbar(im,ax=axs[1],label="Weight normalized within neighbor tokens")
    fig.savefig(args.output/f"{args.scope}_example.png");plt.close(fig)
    diagnostic={"scope":scope_title+"; diagnostic example, not causal interpretation", "model":args.example_model,"scenario_id":str(arrays["scenario_ids"][chosen]),"row_index":chosen,"selection":"Largest CV top1 ADE at1s gap among test scenes; independent of learned-model scores","seed":0,"with_neighbors_top1_ade":float(np.linalg.norm(pred[top]-future,axis=-1).mean()),"without_neighbors_top1_ade":float((removed["trajectories"][0,removed["logits"][0].argmax()]-torch.from_numpy(future)).norm(dim=-1).mean()),"warning":"Removing inputs creates distribution shift. A change in error does not establish that attention identifies a causal influence. After scene self-attention, slot weights refer to contextualized tokens, not isolated raw agents."}
    if "neighbor_attention_mass" in out:
        diagnostic["neighbor_attention_mass_during_gap"]=out["neighbor_attention_mass"][0,31:41].tolist()
    (args.results/"example_diagnostic.json").write_text(json.dumps(diagnostic,indent=2)+"\n")
    # Save a reproducible ranking of errors for later manual failure review.
    rows[(rows.model==args.example_model)&(rows.seed==0)].sort_values("ade_top1",ascending=False).head(25).to_csv(args.results/"failure_cases.csv",index=False)
    bench_indices=np.flatnonzero(arrays["split"]=="test")[:64]
    benchmark_batch=batch_for(bench_indices)
    latency=[]
    for name in LABELS:
        if name in ("cv","ca"):continue
        ckpt_path=args.results/"checkpoints"/f"{name}_seed0.pt"
        if not ckpt_path.exists():continue
        saved=torch.load(ckpt_path,map_location="cpu",weights_only=True)
        m=build_model(name,hidden=saved["hidden"]);m.load_state_dict(saved["state_dict"]);m.eval()
        with torch.no_grad():
            for _ in range(3):m(benchmark_batch)
            began=time.perf_counter()
            for _ in range(10):m(benchmark_batch)
            elapsed=(time.perf_counter()-began)/10
        loss_batch=dict(benchmark_batch)
        for key in ["future","reconstruction","reconstruction_valid"]:
            loss_batch[key]=torch.as_tensor(arrays[key][bench_indices]).float()
        m.zero_grad(set_to_none=True)
        loss,_=training_loss(m(loss_batch),loss_batch);loss.backward()
        active=sum(p.numel() for p in m.parameters() if p.grad is not None)
        latency.append({"model":name,"parameters_allocated":sum(p.numel() for p in m.parameters()),"parameters_connected_to_training_loss":active,"batch_size":len(bench_indices),"milliseconds_per_batch":elapsed*1000,"milliseconds_per_example_amortized":elapsed*1000/len(bench_indices),"device":"CPU","threads":2,"warmups":3,"repeats":10})
    (args.results/"runtime.json").write_text(json.dumps(latency,indent=2)+"\n")
    print(json.dumps({"figures":str(args.output),"example":diagnostic,"runtime":latency},indent=2))


if __name__=="__main__":main()
