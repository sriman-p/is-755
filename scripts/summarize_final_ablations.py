#!/usr/bin/env python3
"""Summarize predeclared retrained controls on exactly matched external targets."""
import json
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from final_statistics import clustered_comparison,holm_adjust


def read_frame(path):
    frame=pd.read_csv(path,dtype={'scenario_id':str,'target_id':str,'group_id':str})
    identity=['model','seed','scenario_id','target_id','gap_seconds']
    if frame.duplicated(identity).any():raise ValueError('Duplicate ablation target/mask/seed')
    return frame


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/final')
    args=parser.parse_args()
    base=args.output;selection=json.loads((base/'selection_frozen.json').read_text())
    model=selection['selected_model'];main_frame=read_frame(base/'external/predictions.csv')
    reference=main_frame[(main_frame.model==model)&(main_frame.gap_seconds==1)]
    keys=['scenario_id','target_id','group_id']
    target=reference.groupby(keys)[['ade_point','gap_end_error']].mean()
    cases=[('main',8,32,'none'),('no_neighbors',0,32,'no_neighbors'),('no_maps',8,0,'no_maps'),
           ('context16_32',16,32,'none'),('context8_64',8,64,'none'),('context16_64',16,64,'none')]
    rows=[];contrasts=[]
    for name,neighbors,maps,removal in cases:
        if name=='main':frame=reference.copy()
        else:
            folder=base/'ablations'/name/('external' if removal=='none' else 'external_'+removal)
            frame=read_frame(folder/'predictions.csv')
            if set(frame.model)!={model} or set(frame.seed)!={0,1,2}:raise ValueError('Wrong ablation model/seed set')
            frame=frame[frame.gap_seconds==1]
        if not (frame.groupby(keys).seed.nunique()==3).all():raise ValueError('Incomplete ablation seed pairs')
        if not np.isfinite(frame[['ade_point','gap_end_error','minade6']].to_numpy()).all():raise ValueError('Nonfinite ablation metric')
        score=frame.groupby(keys)[['ade_point','gap_end_error']].mean()
        if set(score.index)!=set(target.index):raise ValueError('Ablation target/source-group cohort changed')
        seeds=frame.groupby('seed')[['ade_point','gap_end_error','minade6']].mean()
        rows.append(dict(name=name,model=model,neighbor_cap=neighbors,map_point_cap=maps,seed_count=3,
            pointADE1=float(seeds.ade_point.mean()),pointADE1_sd=float(seeds.ade_point.std()),
            gapend1=float(seeds.gap_end_error.mean()),minADE6_1=float(seeds.minade6.mean()),
            comparison_kind='main' if name=='main' else 'retrained',
            target_pairs=len(score),source_groups=len(set(score.index.get_level_values('group_id')))))
        if name!='main':
            joined=pd.DataFrame({'control':score.ade_point,'main':target.ade_point}).sort_index()
            result=clustered_comparison(joined.control-joined['main'],joined.index.get_level_values('group_id'))
            result.update(case=name,metric='ade_point',gap_seconds=1.,baseline=model,
                direction='negative favors the retrained control; positive favors primary8/32 model')
            contrasts.append(result)
    for item,adjusted in zip(contrasts,holm_adjust([x['approximate_centered_bootstrap_p'] if x['approximate_centered_bootstrap_p'] is not None else 1. for x in contrasts])):
        item['holm_adjusted_approximate_p']=adjusted if item['approximate_centered_bootstrap_p'] is not None else None
    output=dict(selection=dict(model=model,rule=selection['selection_rule'],mean_validation_score=selection['mean_validation_score']),
        rows=rows,exploratory_five_control_family=contrasts,
        inference='Five predeclared control-minus-main pointADE comparisons;20,000 centered source-cluster draws andHolm within5. Gap endpoint/minADE are descriptive.',
        interpretation='Retraining changes the learned estimator under a fixed input policy; effects do not identify causal influence of physical road users.')
    destination=base/'analysis/ablation_comparison.json';destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(output,indent=2)+'\n');print(destination)


if __name__=='__main__':main()
