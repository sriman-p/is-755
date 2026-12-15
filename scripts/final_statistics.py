#!/usr/bin/env python3
"""Frozen primary CI and exploratory Holm-adjusted source-cluster comparisons.

The bootstrap conditions on fitted seeds and detected source groups. It does
not account for unidentified cross-source dependence or offer a finite-sample
randomization guarantee. Centered null draws are ratio-estimator deviations,
not sign proportions or unweighted averages of source means.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_final_experiments import MAIN_MODELS,strict_primary_contrast,assert_prediction_matrix,load_data


def clustered_comparison(differences,groups,draws=20000,seed=2026):
    d=np.asarray(differences,dtype=float);g=np.asarray(groups,dtype=str)
    unique,inverse=np.unique(g,return_inverse=True)
    if not len(d) or len(unique)<2 or not np.isfinite(d).all():raise ValueError('Need finite pairs from at least two source groups')
    sums=np.bincount(inverse,weights=d);counts=np.bincount(inverse)
    delta=float(d.mean());rng=np.random.default_rng(seed)
    residual=sums-delta*counts
    if np.all(np.abs(residual)<=1e-12*max(1.,float(np.max(np.abs(sums))))):
        return dict(difference_m=delta,ci95=None,approximate_centered_bootstrap_p=None,
            inference_status='not_estimable_zero_empirical_cluster_variation',source_groups=len(unique),
            target_pairs=len(d),draws=0,direction='negative favors named neural method; positive favors baseline',
            estimand='selected-target mean after averaging fitted seeds; source-level resampling with target-count denominators')
    boot=[]
    for offset in range(0,draws,2000):
        index=rng.integers(0,len(unique),size=(min(2000,draws-offset),len(unique)))
        boot.extend((sums[index].sum(1)/counts[index].sum(1)).tolist())
    boot=np.asarray(boot);null=boot-delta
    p=float((1+np.sum(np.abs(null)>=abs(delta)))/(draws+1))
    return dict(difference_m=delta,ci95=[float(x) for x in np.quantile(boot,[.025,.975])],
        approximate_centered_bootstrap_p=p,inference_status='exploratory_asymptotic_cluster_bootstrap',source_groups=len(unique),target_pairs=len(d),draws=draws,
        direction='negative favors named neural method; positive favors baseline',
        estimand='selected-target mean after averaging fitted seeds; source-level resampling with target-count denominators')


def holm_adjust(pvalues):
    p=np.asarray(pvalues,float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid p values')
    order=np.argsort(p,kind='stable');adjusted=np.empty(len(p));previous=0.
    for rank,index in enumerate(order):
        previous=max(previous,(len(p)-rank)*p[index]);adjusted[index]=min(previous,1.)
    return adjusted.tolist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'artifacts/final/external')
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/final/analysis/statistical_comparisons.json')
    parser.add_argument('--external-data',type=Path,default=ROOT/'data/processed/womd_final_external.npz')
    args=parser.parse_args()
    frame=pd.read_csv(args.results/'predictions.csv',dtype={'scenario_id':str,'target_id':str,'group_id':str})
    if set(frame.model)!=set(MAIN_MODELS):raise ValueError('All14predeclared methods required')
    if frame.duplicated(['model','seed','scenario_id','target_id','gap_seconds']).any():raise ValueError('Duplicate model/seed/target/mask row')
    external=load_data(args.external_data)
    assert_prediction_matrix(frame.to_dict('records'),external,list(MAIN_MODELS),[0,1,2])
    if not np.all(frame.group_id.to_numpy()==external['group_ids'][frame.row_index.to_numpy(dtype=int)]):
        raise ValueError('External source-group identity mismatch')
    at1=frame[frame.gap_seconds==1]
    if not np.isfinite(at1['ade_point'].to_numpy(dtype=float)).all():raise ValueError('Nonfinite point forecast errors would invalidate complete seed averaging')
    primary_rows=at1[at1.model.isin(['learned_gru','distance_gru'])]
    if not np.isfinite(primary_rows['gap_end_error'].to_numpy(dtype=float)).all():raise ValueError('Nonfinite primary endpoint errors')
    keys=['scenario_id','target_id','group_id']
    cv=at1[at1.model=='cv'].set_index(keys)['ade_point']
    if cv.index.duplicated().any():raise ValueError('Duplicated baseline pair')
    comparisons=[]
    for name in MAIN_MODELS:
        if name in ('cv','ca'):continue
        sub=at1[at1.model==name]
        if set(sub.seed)!={0,1,2} or not (sub.groupby(keys).seed.nunique()==3).all():raise ValueError('Incomplete three-seed pairing')
        score=sub.groupby(keys)['ade_point'].mean()
        if set(score.index)!=set(cv.index):raise ValueError('Unmatched named/baseline target cohort')
        joined=pd.DataFrame({'named':score,'cv':cv}).sort_index()
        result=clustered_comparison(joined.named-joined.cv,joined.index.get_level_values('group_id'))
        result.update(model=name,baseline='cv',metric='ade_point',gap_seconds=1.,seed_count=3)
        comparisons.append(result)
    # Non-estimable contrasts remain in the12-test family conservatively as p1,
    # while their displayed p and CI stay missing rather than invented.
    for item,adjusted in zip(comparisons,holm_adjust([x['approximate_centered_bootstrap_p'] if x['approximate_centered_bootstrap_p'] is not None else 1. for x in comparisons])):
        item['holm_adjusted_approximate_p']=adjusted if item['approximate_centered_bootstrap_p'] is not None else None
    primary=strict_primary_contrast(frame.to_dict('records'))
    saved=json.loads((args.results/'summary.json').read_text())['primary_paired_contrast']
    if not np.isclose(primary['difference'],saved['difference']) or not np.allclose(primary['ci95'],saved['ci95']):
        raise ValueError('Primary contrast does not reproduce saved summary')
    result=dict(primary_preserved=primary,exploratory_family=comparisons)
    result.update(procedure='12 prespecified neural-minus-CV one-second pointADE comparisons; 20,000 paired source-cluster draws; two-sided centered-null approximate p; Holm stepdown.',
        bootstrap_seed=2026,numpy_version=np.__version__,quantile_method='linear',
        cluster_order='lexicographically sorted group_id',common_resampling='same source order and seed across all12contrasts',
        limitations=['Nominal95% intervals are not multiplicity-adjusted; Holm applies to the reported approximate p values.',
        'Inference is conditional on three fitted training/sampling seeds and detected source groups.',
        'Centered cluster-bootstrap p values are asymptotic approximations, not exact randomized-treatment tests.',
        'Cross-record source dependence may remain after negative overlap screening.',
        'Architecture family, parameter count, objective, and sampled point-decision rule differ; a difference does not isolate one mechanism.'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(args.output)


if __name__=='__main__':main()
