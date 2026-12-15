"""Plot final cohort/input statistics without inspecting external prediction errors."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=Path("data/processed/womd_final"))
    parser.add_argument("--output", type=Path, default=Path("output/figures/final_cohort_eda.png"))
    args = parser.parse_args()
    fit = np.load(str(args.prefix) + "_train.npz")
    external = np.load(str(args.prefix) + "_external.npz")
    mf = json.loads(Path(str(args.prefix) + "_train.manifest.json").read_text())
    me = json.loads(Path(str(args.prefix) + "_external.manifest.json").read_text())
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.grid": True, "grid.alpha": .18})
    fig, axes = plt.subplots(2,2,figsize=(11,7.5),layout="constrained")
    labels = ["Training", "Validation", "External test"]
    counts = [mf["groups_by_split"]["train"],mf["groups_by_split"]["val"],me["groups_by_split"]["test"]]
    colors=["#1d6d82","#769f52","#d98d2b"]
    bars=axes[0,0].bar(labels,counts,color=colors)
    for bar in bars:
        axes[0,0].text(bar.get_x()+bar.get_width()/2,bar.get_height()+12,str(int(bar.get_height())),ha="center")
    axes[0,0].set(title="A. Groups remain separate across all splits",ylabel="Contributing source / trajectory groups",ylim=(0,max(counts)*1.15))
    targets=[mf["targets_by_split"]["train"],mf["targets_by_split"]["val"],me["targets_by_split"]["test"]]
    bars=axes[0,1].bar(labels,targets,color=colors)
    for bar in bars:
        axes[0,1].text(bar.get_x()+bar.get_width()/2,bar.get_height()+20,str(int(bar.get_height())),ha="center")
    axes[0,1].set(title="B. Every target supplies four missing-state settings",ylabel="Selected vehicle targets",ylim=(0,max(targets)*1.15))
    x=np.arange(2)
    raw=[100*m["all_eligible_speed_at_observed_index20"]["moving_at_least1mps"]/m["all_eligible_targets"] for m in [mf,me]]
    selected=[100*m["selected_speed_at_observed_index20"]["moving_at_least1mps"]/m["selected_targets"] for m in [mf,me]]
    axes[1,0].bar(x-.18,raw,.36,color="#769f52",label="All eligible vehicles")
    axes[1,0].bar(x+.18,selected,.36,color="#1d6d82",label="At most two ID-hash-selected / source")
    axes[1,0].set(xticks=x,xticklabels=["Fit / tune sources","External sources"],ylabel="Vehicles moving >=1 m/s at observed index 20 (%)",title="C. Source balancing changes the selected population",ylim=(0,55))
    axes[1,0].legend(frameon=False,fontsize=8,loc="upper left")
    for a,label,color in [(fit,"Fit / tune", "#1d6d82"),(external,"External", "#d98d2b")]:
        values=np.sort(a["neighbor_count_before_cap"][a["gap_steps"]==10])
        axes[1,1].plot(values,np.arange(1,len(values)+1)/len(values),label=label,color=color)
    axes[1,1].axvline(8,color="#333333",linestyle="--",label="Primary cap: 8")
    axes[1,1].set(xlabel="Available neighbors within 50 m, before truncation",ylabel="Cumulative fraction of selected targets",title="D. The context cap is a material limitation",xlim=(0,80),ylim=(0,1.02))
    axes[1,1].legend(frameon=False,fontsize=8,loc="lower right")
    fig.suptitle("Final registered WOMD cohorts: new 20 s fit/tune sources + reserved official validation\n2,251 fit/tune targets; 561 external targets; no external performance used in selection",fontsize=12,fontweight="bold")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=180);plt.close(fig)
    print(str(args.output))


if __name__=="__main__":
    main()
