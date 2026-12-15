#!/usr/bin/env python3
"""Independently verify saved final evidence without fitting or changing models.

Default invocation audits the main experiment and writes a review JSON. Visual
artifact review and a separate explicit reviewer approval are still required
for final_release_passed. A new check never overwrites an approved release.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=ROOT/'artifacts/final/analysis/final_release_independent_audit.json')
parser.add_argument('--supplementary',action='store_true',help='Also require and independently audit all 15 completed retrained controls and their statistics')
parser.add_argument('--runtime',action='store_true',help='Also audit saved timing provenance and independently recompute loss-connected parameter counts; does not rerun timings')
args=parser.parse_args()
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from is755_motion import data as raw
from is755_motion.models import build_model, constant_velocity, constant_acceleration, training_loss
from run_final_experiments import MAIN_MODELS, KINEMATIC, FINAL_METRICS, FinalDataset, strict_primary_contrast, verify_completed_run, current_code_hashes
from final_statistics import clustered_comparison, holm_adjust

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read_json(path):
    return json.loads((ROOT / path).read_text())

torch.set_num_threads(1)
result = {'audited_at_utc': datetime.now(timezone.utc).isoformat(), 'checks': {}}
checks = result['checks']
final = ROOT / 'artifacts/final'
frame = pd.read_csv(final / 'external/predictions.csv', dtype={'scenario_id': str, 'target_id': str, 'group_id': str})
arrays = {k:v for k,v in np.load(ROOT / 'data/processed/womd_final_external.npz').items()}
fit = {k:v for k,v in np.load(ROOT / 'data/processed/womd_final_train.npz').items()}
summary = read_json('artifacts/final/external/summary.json')
selection = read_json('artifacts/final/selection_frozen.json')
opening = read_json('artifacts/final/external_opened.json')
sealed = read_json('artifacts/final/training_complete.json')
assert set(frame.model) == set(MAIN_MODELS)
assert len(frame) == 2244 * 38 == 85272
assert not frame.duplicated(['model', 'seed', 'row_index']).any()
for name in MAIN_MODELS:
    for seed in ([0] if name in KINEMATIC else [0,1,2]):
        sub = frame[(frame.model==name) & (frame.seed==seed)].sort_values('row_index')
        np.testing.assert_array_equal(sub.row_index, np.arange(2244))
        for column, field in [('scenario_id','scenario_ids'), ('target_id','target_ids'), ('group_id','group_ids')]:
            np.testing.assert_array_equal(sub[column].astype(str), arrays[field].astype(str))
        np.testing.assert_array_equal(sub.gap_seconds, arrays['gap_steps']/10)
        assert set(sub.modes) == ({1} if name in KINEMATIC else {6})
        expected_rule = 'mean_of_six_unranked_samples' if name in ('conditional_vae','trajectory_diffusion') else 'highest_logit'
        assert set(sub.forecast_rule)=={expected_rule}
        for metric in FINAL_METRICS:
            invalid = ~np.isfinite(sub[metric])
            np.testing.assert_array_equal(invalid, arrays['gap_steps']==0 if metric.startswith('gap_') else np.zeros(2244,dtype=bool))
checks['complete_matrix'] = {'methods':14,'neural_fits':36,'prediction_rows':len(frame),'external_examples':2244,'target_instances':len(set(zip(arrays['scenario_ids'],arrays['target_ids']))),'source_groups':len(set(arrays['group_ids'])),'forecast_modes_and_rules':'exact'}

verified=[]
candidate_scores={}
for name in MAIN_MODELS:
    if name in KINEMATIC: continue
    values=[]
    for seed in (0,1,2):
        directory=final/'runs'/f'{name}_seed{seed}_none'
        complete,config=verify_completed_run(directory)
        assert config['code_sha256']==current_code_hashes()
        assert config['data_sha256']==sha(ROOT/'data/processed/womd_final_train.npz')
        assert all(config[k]==v for k,v in {'epochs':18,'batch_size':128,'hidden':48,'learning_rate':.001,'device':'cpu','threads':2}.items())
        training=pd.read_csv(directory/'training.csv')
        assert list(training.epoch)==list(range(1,19))
        assert int(training.loc[training.val_score.idxmin(),'epoch'])==complete['selected_epoch']
        validation=pd.read_csv(directory/'validation_predictions.csv')
        score=float(validation.ade_point.mean()+validation.gap_end_error.mean())
        np.testing.assert_allclose(score,complete['validation_score'],atol=1e-12,rtol=1e-12)
        proof=next(x for x in sealed['fits'] if x['model']==name and x['seed']==seed)
        assert proof==complete
        values.append(score);verified.append((name,seed))
    candidate_scores[name]=float(np.mean(values))
assert min(candidate_scores,key=lambda x:(candidate_scores[x],x))==selection['selected_model']=='scene_attention'
np.testing.assert_allclose(candidate_scores['scene_attention'],selection['mean_validation_score'],atol=1e-12,rtol=1e-12)
assert selection['training_complete_sha256']==sha(final/'training_complete.json')
assert selection['protocol_sha256']==opening['protocol_sha256']==sha(final/'protocol.json')
assert opening['selection_frozen_sha256']==sha(final/'selection_frozen.json')
delay=(datetime.fromisoformat(opening['opened_at_utc'])-datetime.fromisoformat(selection['frozen_at_utc'])).total_seconds()
assert delay>0
checks['main_fit_provenance']={'verified_fits':len(verified),'budget_and_18_epoch_histories':'exact','checkpoint_and_validation_csv_hashes':'exact','selected_model':selection['selected_model'],'mean_validation_score':candidate_scores['scene_attention'],'selection_precedes_opening_seconds':delay}

# Independent group ratios: average fitted seeds within each target, never count
# the 3 seed copies as 3 independent subjects. Preserve encountered source order
# to reproduce the frozen primary RNG mapping, not its production helper.
one=frame[frame.gap_seconds==1]
pair=one[one.model.isin(['learned_gru','distance_gru'])]
seedmeans=pair.groupby(['scenario_id','target_id','group_id','model'],sort=False).gap_end_error.mean().unstack('model')
differences=seedmeans.learned_gru-seedmeans.distance_gru
source_order=list(dict.fromkeys(one[one.model=='learned_gru'].group_id))
group_diffs=[differences[differences.index.get_level_values('group_id')==g].to_numpy() for g in source_order]
sums=np.array([x.sum() for x in group_diffs]);counts=np.array([len(x) for x in group_diffs])
rng=np.random.default_rng(2026)
draws=np.array([sum(sums[i])/sum(counts[i]) for i in rng.integers(0,len(sums),size=(2000,len(sums)))])
primary={'difference':float(differences.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist()}
for output in [summary['primary_paired_contrast'],strict_primary_contrast(frame.to_dict('records'))]:
    np.testing.assert_allclose(primary['difference'],output['difference'],atol=1e-14,rtol=1e-12)
    np.testing.assert_allclose(primary['ci95'],output['ci95'],atol=1e-14,rtol=1e-12)
assert primary['ci95'][0]<0<primary['ci95'][1]
checks['independent_primary_bootstrap']=dict(primary,source_groups=len(sums),target_pairs=len(differences),draws=2000,seed_copies_counted_as_targets=False)

# Verify the exact exploratory helper against independent source-resampling
# ratio reference, both with all actual 12 contrasts and unbalanced toy groups.
saved_stats=read_json('artifacts/final/analysis/statistical_comparisons.json')
refs=[]
for item in saved_stats['exploratory_family']:
    named=one[one.model==item['model']].groupby(['scenario_id','target_id','group_id']).ade_point.mean()
    cv=one[one.model=='cv'].set_index(['scenario_id','target_id','group_id']).ade_point
    joined=pd.DataFrame({'named':named,'cv':cv}).sort_index()
    d=(joined.named-joined.cv).to_numpy();g=joined.index.get_level_values('group_id').to_numpy()
    levels=sorted(set(g));chunks=[d[g==x] for x in levels]
    gs=np.array([x.sum() for x in chunks]);gc=np.array([len(x) for x in chunks])
    ids=np.random.default_rng(2026).integers(len(levels),size=(20000,len(levels)))
    boots=gs[ids].sum(1)/gc[ids].sum(1)
    delta=float(d.mean());p=float((1+np.sum(np.abs(boots-delta)>=abs(delta)))/20001)
    ci=np.quantile(boots,[.025,.975])
    direct=clustered_comparison(d,g)
    for actual in [item,direct]:
        np.testing.assert_allclose(actual['difference_m'],delta,atol=1e-14,rtol=1e-12)
        np.testing.assert_allclose(actual['ci95'],ci,atol=1e-14,rtol=1e-12)
        assert actual['approximate_centered_bootstrap_p']==p
    refs.append(p)
# Equivalent closed-form max over earlier order statistics, independent of
# production step-down implementation. Tie handling must produce same values.
order=sorted(range(len(refs)),key=refs.__getitem__)
adjusted=[0.]*len(refs)
for rank,i in enumerate(order): adjusted[i]=min(1.,max((len(refs)-j)*refs[order[j]] for j in range(rank+1)))
np.testing.assert_allclose(adjusted,holm_adjust(refs),atol=0,rtol=0)
np.testing.assert_allclose(adjusted,[x['holm_adjusted_approximate_p'] for x in saved_stats['exploratory_family']],atol=0,rtol=0)
toy=np.array([-1.,0.,2.,5.,9.,-3.]);tg=np.array(['a','a','b','c','c','c'])
toyout=clustered_comparison(toy,tg,draws=101,seed=17)
toyids=np.random.default_rng(17).integers(3,size=(101,3));ts=np.array([-1,2,11]);tc=np.array([2,1,3]);tb=ts[toyids].sum(1)/tc[toyids].sum(1)
np.testing.assert_allclose(toyout['ci95'],np.quantile(tb,[.025,.975]))
assert toyout['approximate_centered_bootstrap_p']==float((1+np.sum(np.abs(tb-toy.mean())>=abs(toy.mean())))/102)
zero=clustered_comparison([3.,3.,3.],['a','a','b'])
assert zero['ci95'] is None and zero['approximate_centered_bootstrap_p'] is None
checks['exploratory_statistics']={'contrasts':len(refs),'ratio_bootstrap_and_centered_p':'all12 exact vs independent NumPy reference','holm':'all12 exact vs independent closed-form reference','unbalanced_toy_and_degenerate_case':'pass'}

# Compare summary values to CSV using distinct formulas.
for row in summary['by_gap']:
    sub=frame[(frame.model==row['model'])&(frame.gap_seconds==row['gap_seconds'])]
    for metric in FINAL_METRICS:
        actual=float(sub[metric].mean())
        if np.isnan(actual): assert row[metric] is None
        else: np.testing.assert_allclose(actual,row[metric],atol=1e-12,rtol=1e-12)
checks['summary_from_predictions']='all14 x4gaps x11metrics reproduce'

# Metadata-defined strata must be common across methods and retain true target
# and source counts, even though every neural method has three fitted copies.
speed=arrays['speed_at_index20']
neighbor_count=arrays['neighbors_valid'][:,40].sum(1)
final_speed=np.linalg.norm(arrays['future'][:,-1]-arrays['future'][:,-6],axis=-1)/(arrays['relative_times'][:,70]-arrays['relative_times'][:,65])
direction=arrays['future'][:,-1]-arrays['future'][:,0]
angle=np.abs(np.arctan2(direction[:,1],direction[:,0]))
motion=np.where(speed<1,'slow_or_stationary',np.where(final_speed<speed-2,'braking',np.where(angle>np.deg2rad(15),'turning','other_moving')))
ix=frame.row_index.to_numpy()
np.testing.assert_array_equal(frame.moving_at_index20,(speed>=1)[ix])
np.testing.assert_array_equal(frame.neighbor_count,neighbor_count[ix])
np.testing.assert_array_equal(frame.density,np.where(neighbor_count<4,'sparse','crowded')[ix])
np.testing.assert_array_equal(frame.motion,motion[ix])
np.testing.assert_allclose(frame.sample_weight,arrays['sample_weight'][ix],atol=0,rtol=1e-15)
for section,fields in [('by_motion',['model','gap_seconds','motion']),('by_moving',['model','gap_seconds','moving_at_index20']),
                       ('by_density',['model','gap_seconds','density']),('vehicle_weighted_by_gap',['model','gap_seconds'])]:
    grouped=frame.groupby(fields)
    assert len(summary[section])==len(grouped)
    for row in summary[section]:
        sub=grouped.get_group(tuple(row[k] for k in fields))
        assert row['examples']==len(sub.drop_duplicates(['scenario_id','target_id','gap_seconds']))
        assert row['source_groups']==sub.group_id.nunique() and row['seed_count']==sub.seed.nunique()
        assert row['evaluations_including_seeds']==len(sub)
        for metric in FINAL_METRICS:
            values=sub[metric].to_numpy();valid=np.isfinite(values)
            if not valid.any():assert row[metric] is None;continue
            expected=float(np.average(values[valid],weights=sub.sample_weight.to_numpy()[valid])) if section=='vehicle_weighted_by_gap' else float(values[valid].mean())
            np.testing.assert_allclose(row[metric],expected,atol=1e-12,rtol=1e-12)
checks['subgroup_and_weighted_exports']='all future-label heuristics, observed motion/density labels, target/group/seed counts and all11metric means independently reproduce for all4 summary sections'

# Raw checksums and actual small-record replays; no reliance on a cached pass.
records=[]
rebuilt_examples=0
for cohort in ('train','external'):
    manifest=read_json(f'data/processed/womd_final_{cohort}.manifest.json')
    for source in manifest['sources']:
        assert sha(ROOT/source['path'])==source['sha256']
        records.append(source['path'])
    a=fit if cohort=='train' else arrays
    inventory=pd.read_csv(ROOT/f'data/processed/womd_final_{cohort}.sources.csv',dtype={'scenario_id':str,'group_id':str})
    # First and last target-contributing records provide separate records and
    # both cohorts; source source IDs are read from actual TFRecord payloads.
    choices=inventory[(inventory.selected_targets>0)&(~inventory.quarantined)].iloc[[0,-1]]
    for _,record in choices.iterrows():
        scene=None
        for index,payload in enumerate(raw.iter_tfrecord(ROOT/record.source_file)):
            if index==int(record.record_index):
                scene=raw.parse_scenario(payload);break
        assert scene['scenario_id']==record.scenario_id
        eligible=[t for i,t in enumerate(scene['tracks']) if t['type']==1 and i!=scene['sdc_index'] and t['valid'][:71].all()]
        key=lambda t:hashlib.sha256(f"7552026:target:{scene['scenario_id']}:{t['id']}".encode()).hexdigest()
        selected=sorted(eligible,key=key)[:2]
        examples,_=raw.build_examples(scene,split=record.split,group_id=record.group_id,target_ids={t['id'] for t in selected})
        for example in examples:
            rebuilt_examples+=1
            i=np.flatnonzero((a['scenario_ids']==example['scenario_ids'])&(a['target_ids']==example['target_ids'])&(a['gap_steps']==example['gap_steps']))
            assert len(i)==1
            for field,value in example.items(): np.testing.assert_array_equal(value,a[field][i[0]],err_msg=f'raw replay {field}')
checks['raw_source_data']={'source_checksums_verified':len(records),'source_records_rebuilt':4,'examples_rebuilt':rebuilt_examples,'all_rebuilt_base_fields':'bitwise exact'}

for a,label in [(fit,'fit_tune'),(arrays,'external')]:
    assert np.all(a['target'][~a['target_valid']]==0)
    assert np.all(a['neighbors'][~a['neighbors_valid']]==0)
    assert np.all(a['target_valid'].sum(1)==21)
    assert np.all(a['target_valid'][:,20])
    for split in set(a['split']):
        sub=a['split']==split
        checks.setdefault('cohort_counts',{})[str(split)]={'examples':int(sub.sum()),'target_instances':len(set(zip(a['scenario_ids'][sub],a['target_ids'][sub]))),'groups':len(set(a['group_ids'][sub]))}
    for suffix in ('context16_32','context8_64','context16_64'):
        larger=np.load(ROOT/f'data/processed/womd_final_{suffix}_{"train" if label=="fit_tune" else "external"}.npz')
        for k in a:
            v=larger[k]
            if k in ('neighbors','neighbors_valid'):v=v[:,:,:8]
            elif k=='neighbor_ids':v=v[:,:8]
            elif k in ('maps','map_valid'):v=v[:,:32]
            np.testing.assert_array_equal(a[k],v,err_msg=f'{suffix}:{k}')
groups=[set(fit['group_ids'][fit['split']==s]) for s in ('train','val')]+[set(arrays['group_ids'])]
assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i))
for item in read_json('artifacts/final_data_verification.json')['datasets']:
    assert sha(ROOT/item['path'])==item['sha256']
checks['cohort_invariants']='all8 dataset hashes exact; train/val/external groups disjoint; all3 context variants share all primary fields/prefixes bitwise; 21 observed inputs, hidden inputs zero'

# Replay raw checkpoint outputs and recompute metric formulas in float64.
mask10=np.flatnonzero(arrays['gap_steps']==10)
speed=arrays['speed_at_index20'][mask10]
chosen=mask10[np.argsort(speed)[[0,len(speed)//2,-1]]]
indices=np.concatenate([np.arange(i-2,i+2) for i in chosen])
assert set(arrays['gap_steps'][indices])=={0,5,10,20}
spots=[]
for name in MAIN_MODELS:
    seeds=(0,1,2) if name in ('conditional_vae','trajectory_diffusion') else (0,)
    for seed in seeds:
        batch=next(iter(DataLoader(FinalDataset(arrays,indices,name,seed),batch_size=len(indices))))
        if name in KINEMATIC:
            model=constant_acceleration if name=='ca' else constant_velocity
        else:
            saved=torch.load(final/'runs'/f'{name}_seed{seed}_none'/'best.pt',weights_only=True,map_location='cpu')
            model=build_model(name,hidden=saved['hidden'],modes=saved['modes']);model.load_state_dict(saved['state_dict']);model.eval()
        with torch.no_grad(): output=model(batch)
        altered={k:v.clone() for k,v in batch.items()}
        altered['future'].fill_(987654);altered['reconstruction'].fill_(-987654);altered['reconstruction_valid'].zero_()
        with torch.no_grad(): guarded=model(altered)
        for k,value in output.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,guarded[k],rtol=0,atol=0)
        # Later neighbor states cannot alter an earlier reconstruction prefix.
        longest=np.flatnonzero(arrays['gap_steps']==20)
        prefix_row=longest[np.argmax(arrays['neighbors_valid'][longest].sum((1,2)))]
        prefixbatch=next(iter(DataLoader(FinalDataset(arrays,np.array([prefix_row]),name,seed),batch_size=1)))
        modified={k:v.clone() for k,v in prefixbatch.items()}
        modified['neighbors'][:,31:]+=modified['neighbors_valid'][:,31:,:,None]*12345
        with torch.no_grad():
            prefix_original=model(prefixbatch);prefix_modified=model(modified)
        torch.testing.assert_close(prefix_original['reconstruction'][:,:10],prefix_modified['reconstruction'][:,:10],rtol=0,atol=0)
        paths=output['trajectories'].double().numpy();truth=batch['future'].double().numpy();rec=output['reconstruction'].double().numpy()
        ranked=name not in ('conditional_vae','trajectory_diffusion')
        prob=torch.softmax(output['logits'].double(),-1).numpy() if ranked else np.full(paths.shape[:2],1/paths.shape[1])
        selected=paths[np.arange(len(indices)),output['logits'].argmax(-1).numpy() if ranked else np.zeros(len(indices),dtype=int)]
        point=selected if ranked else paths.mean(1)
        errors=np.linalg.norm(paths-truth[:,None],axis=-1);pe=np.linalg.norm(point-truth,axis=-1);se=np.linalg.norm(selected-truth,axis=-1)
        flat=paths.reshape(len(indices),paths.shape[1],-1)/np.sqrt(30);actual=truth.reshape(len(indices),-1)/np.sqrt(30)
        energy=(prob*np.linalg.norm(flat-actual[:,None],axis=-1)).sum(1)-.5*(prob[:,:,None]*prob[:,None,:]*np.linalg.norm(flat[:,:,None]-flat[:,None,:],axis=-1)).sum((1,2))
        measures={'ade_point':pe.mean(1),'fde_point':pe[:,-1],'ade_selected':se.mean(1),'fde_selected':se[:,-1],'minade6':errors.mean(2).min(1),'minfde6':errors[:,:,-1].min(1),'mean_sample_ade':errors.mean((1,2)),'energy_score':energy,'sample_spread':np.sqrt(np.square(paths-paths.mean(1,keepdims=True)).sum(-1).mean((1,2)))}
        comparison=frame[(frame.model==name)&(frame.seed==seed)].set_index('row_index').loc[indices]
        maxdiff=0.
        for metric,values in measures.items():
            np.testing.assert_allclose(values,comparison[metric],rtol=2e-4,atol=2e-4,err_msg=f'{name}:{metric}')
            maxdiff=max(maxdiff,float(np.max(np.abs(values-comparison[metric].to_numpy()))))
        for j,i in enumerate(indices):
            gap=int(arrays['gap_steps'][i])
            if not gap:continue
            ge=np.linalg.norm(rec[j,:gap]-arrays['reconstruction'][i,:gap].astype(float),axis=-1)
            np.testing.assert_allclose([ge.mean(),ge[-1]],comparison.iloc[j][['gap_mean_error','gap_end_error']].to_numpy(float),rtol=2e-4,atol=2e-4)
        if not ranked:
            # Random sampling identity and output must be invariant to batching.
            singleton=next(iter(DataLoader(FinalDataset(arrays,indices[:1],name,seed),batch_size=1)))
            with torch.no_grad(): singleout=model(singleton)
            torch.testing.assert_close(singleout['trajectories'][0],output['trajectories'][0],rtol=2e-4,atol=2e-4)
        spots.append({'model':name,'seed':seed,'examples':len(indices),'max_absolute_metric_difference':maxdiff})
checks['checkpoint_spot_inference']={'replayed_method_seed_pairs':len(spots),'replayed_examples':sum(s['examples'] for s in spots),'families':14,'metric_reference':'independent NumPy float64, all11 metrics','label_poisoning':'all outputs bitwise invariant','future_neighbor_prefix_causality':'all18 method/seed combinations bitwise invariant before perturbation time','generative_all3seeds_batch_invariance':'pass','details':spots}
if args.supplementary:
    extra_proof=read_json('artifacts/final/ablations/training_complete.json')
    assert len(extra_proof['fits'])==15 and extra_proof['selected_model']==selection['selected_model']
    model_name=selection['selected_model']
    cases=[('no_neighbors','womd_final','no_neighbors'),('no_maps','womd_final','no_maps'),
           ('context16_32','womd_final_context16_32','none'),('context8_64','womd_final_context8_64','none'),
           ('context16_64','womd_final_context16_64','none')]
    controls=read_json('artifacts/final/analysis/ablation_comparison.json')
    assert len(controls['rows'])==6 and len(controls['exploratory_five_control_family'])==5
    control_refs=[];control_details=[]
    for case,prefix,removal in cases:
        folder=final/'ablations'/case
        fit_path=ROOT/'data/processed'/f'{prefix}_train.npz'
        ext_path=ROOT/'data/processed'/f'{prefix}_external.npz'
        a={k:v for k,v in np.load(ext_path).items()}
        for seed in (0,1,2):
            directory=folder/'runs'/f'{model_name}_seed{seed}_{removal}'
            complete,config=verify_completed_run(directory)
            assert config['code_sha256']==current_code_hashes() and config['data_sha256']==sha(fit_path)
            assert config['model']==model_name and config['seed']==seed and config['ablation']==removal
            assert all(config[k]==v for k,v in {'epochs':18,'batch_size':128,'hidden':48,'learning_rate':.001,'device':'cpu','threads':2}.items())
            assert next(x for x in extra_proof['fits'] if x['case']==case and x['seed']==seed)==dict(case=case,**complete)
            history=pd.read_csv(directory/'training.csv');validation=pd.read_csv(directory/'validation_predictions.csv')
            assert list(history.epoch)==list(range(1,19))
            assert int(history.loc[history.val_score.idxmin(),'epoch'])==complete['selected_epoch']
            np.testing.assert_allclose(validation.ade_point.mean()+validation.gap_end_error.mean(),complete['validation_score'],atol=1e-12,rtol=1e-12)
        extfolder=folder/('external' if removal=='none' else 'external_'+removal)
        control=pd.read_csv(extfolder/'predictions.csv',dtype={'scenario_id':str,'target_id':str,'group_id':str})
        cs=json.loads((extfolder/'summary.json').read_text())
        assert cs['fit_data_sha256']==sha(fit_path) and cs['external_data_sha256']==sha(ext_path)
        assert len(control)==6732 and set(control.model)=={model_name} and set(control.seed)=={0,1,2}
        assert set(control.ablation)=={removal} and not control.duplicated(['seed','row_index']).any()
        for seed in (0,1,2):
            sub=control[control.seed==seed].sort_values('row_index')
            np.testing.assert_array_equal(sub.row_index,np.arange(2244))
            for col,field in [('scenario_id','scenario_ids'),('target_id','target_ids'),('group_id','group_ids')]:
                np.testing.assert_array_equal(sub[col].astype(str),a[field].astype(str))
            np.testing.assert_array_equal(sub.gap_seconds,a['gap_steps']/10)
            assert set(sub.modes)=={6}
            for metric in FINAL_METRICS:
                np.testing.assert_array_equal(~np.isfinite(sub[metric]),a['gap_steps']==0 if metric.startswith('gap_') else np.zeros(2244,dtype=bool))
            saved=torch.load(folder/'runs'/f'{model_name}_seed{seed}_{removal}'/'best.pt',weights_only=True,map_location='cpu')
            model=build_model(model_name,hidden=saved['hidden'],modes=saved['modes']);model.load_state_dict(saved['state_dict']);model.eval()
            batch=next(iter(DataLoader(FinalDataset(a,indices,model_name,seed,removal),batch_size=len(indices))))
            with torch.no_grad():output=model(batch)
            p=output['trajectories'].double().numpy();truth=batch['future'].double().numpy()
            point=p[np.arange(len(indices)),output['logits'].argmax(-1).numpy()] if getattr(model,'ranked_modes',True) else p.mean(1)
            pe=np.linalg.norm(point-truth,axis=-1)
            lookup=sub.set_index('row_index').loc[indices]
            np.testing.assert_allclose(pe.mean(1),lookup.ade_point,rtol=2e-4,atol=2e-4)
            for j,i in enumerate(indices):
                gap=int(a['gap_steps'][i])
                if gap:
                    endpoint=np.linalg.norm(output['reconstruction'][j,gap-1].double().numpy()-a['reconstruction'][i,gap-1].astype(float))
                    np.testing.assert_allclose(endpoint,lookup.gap_end_error.iloc[j],rtol=2e-4,atol=2e-4)
        for row in cs['by_gap']:
            sub=control[control.gap_seconds==row['gap_seconds']]
            for metric in FINAL_METRICS:
                value=float(sub[metric].mean())
                if np.isnan(value):assert row[metric] is None
                else:np.testing.assert_allclose(value,row[metric],atol=1e-12,rtol=1e-12)
        score=control[control.gap_seconds==1].groupby(['scenario_id','target_id','group_id']).ade_point.mean()
        base=one[one.model==model_name].groupby(['scenario_id','target_id','group_id']).ade_point.mean()
        joined=pd.DataFrame({'control':score,'main':base}).sort_index();assert not joined.isna().any().any()
        d=(joined.control-joined['main']).to_numpy();g=joined.index.get_level_values('group_id').to_numpy()
        levels=sorted(set(g));chunks=[d[g==x] for x in levels]
        gs=np.array([x.sum() for x in chunks]);gc=np.array([len(x) for x in chunks])
        ids=np.random.default_rng(2026).integers(len(levels),size=(20000,len(levels)))
        boots=gs[ids].sum(1)/gc[ids].sum(1);delta=float(d.mean())
        pv=float((1+np.sum(np.abs(boots-delta)>=abs(delta)))/20001);ci=np.quantile(boots,[.025,.975])
        published=next(x for x in controls['exploratory_five_control_family'] if x['case']==case)
        np.testing.assert_allclose(published['difference_m'],delta,atol=1e-14,rtol=1e-12)
        np.testing.assert_allclose(published['ci95'],ci,atol=1e-14,rtol=1e-12)
        assert published['approximate_centered_bootstrap_p']==pv
        row=next(x for x in controls['rows'] if x['name']==case)
        stats=control[control.gap_seconds==1].groupby('seed')[['ade_point','gap_end_error','minade6']].mean()
        np.testing.assert_allclose([row['pointADE1'],row['gapend1'],row['minADE6_1'],row['pointADE1_sd']],
            [stats.ade_point.mean(),stats.gap_end_error.mean(),stats.minade6.mean(),stats.ade_point.std()],atol=1e-12,rtol=1e-12)
        control_refs.append(pv);control_details.append({'case':case,'difference_m':delta,'ci95':ci.tolist(),'prediction_rows':len(control),'pointADE1':row['pointADE1'],'gapend1':row['gapend1']})
    order=sorted(range(5),key=control_refs.__getitem__);adj=[0.]*5
    for rank,i in enumerate(order):adj[i]=min(1.,max((5-j)*control_refs[order[j]] for j in range(rank+1)))
    np.testing.assert_allclose(adj,[x['holm_adjusted_approximate_p'] for x in controls['exploratory_five_control_family']],atol=0,rtol=0)
    checks['supplementary_controls']={'verified_fits':15,'full_prediction_rows':33660,'checkpoint_replayed_examples':180,'all_metric_means_and_provenance':'exact','independent_five_control_bootstrap_and_Holm':'exact','details':control_details}
if args.runtime:
    runtime=read_json('artifacts/final/external/runtime.json')
    assert len(runtime['methods'])==14 and {x['model'] for x in runtime['methods']}==set(MAIN_MODELS)
    assert runtime['hardware']['device']=='cpu' and runtime['hardware']['torch_intraop_threads']==2
    captured=datetime.fromisoformat(runtime['captured_local_time']).timestamp()
    complete_files=list((final/'runs').glob('*/complete.json'))+list((final/'ablations').glob('*/runs/*/complete.json'))
    assert len(complete_files)==51 and captured>max(p.stat().st_mtime for p in complete_files)
    validation=np.flatnonzero(fit['split']=='val')[:64]
    parameter_details=[]
    for record in runtime['methods']:
        name=record['model']
        assert record['batch_size']==64 and record['warmup_calls']==3 and record['timed_calls']==10
        assert 0<record['batch_ms_p10']<=record['batch_ms_median']<=record['batch_ms_p90']
        assert np.isfinite([record['batch_ms_mean'],record['batch_ms_median'],record['amortized_ms_per_example']]).all()
        np.testing.assert_allclose(record['amortized_ms_per_example'],record['batch_ms_median']/64,atol=0,rtol=1e-14)
        if name in KINEMATIC:
            assert record['parameters_allocated']==record['parameters_connected_to_training_objective']==0
            assert record['checkpoint_sha256'] is None
            continue
        checkpoint=final/'runs'/f'{name}_seed0_none'/'best.pt'
        assert record['checkpoint_sha256']==sha(checkpoint)
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model=build_model(name,hidden=saved['hidden'],modes=saved['modes']);model.load_state_dict(saved['state_dict']);model.train()
        if hasattr(model,'set_training_progress'):model.set_training_progress(18,18)
        batch=next(iter(DataLoader(FinalDataset(fit,validation,name,0),batch_size=64)))
        torch.manual_seed(755);model.zero_grad(set_to_none=True)
        objective=model.training_objective(batch)[0] if hasattr(model,'training_objective') else training_loss(model(batch),batch)[0]
        objective.backward()
        allocated=sum(p.numel() for p in model.parameters())
        connected=sum(p.numel() for p in model.parameters() if p.grad is not None)
        inactive=[{'name':n,'parameters':p.numel()} for n,p in model.named_parameters() if p.grad is None]
        assert record['parameters_allocated']==allocated and record['parameters_connected_to_training_objective']==connected
        assert record['inactive_parameters']==inactive
        assert record['nonzero_gradient_elements_in_audit']<=connected<=allocated
        parameter_details.append({'model':name,'allocated':allocated,'loss_connected':connected,'median_ms_per_batch64':record['batch_ms_median']})
    checks['runtime_parameter_provenance']={'methods':14,'capture_after_all51fit_files':True,'identical_first64_validation_microbatch':True,
        'seed0_checkpoint_hashes':'exact','allocated_loss_connected_and_inactive_parameters':'independently recomputed for all12 trained methods',
        'timing_statistics':'finite, ordered quantiles, exact batch64 amortization; timings retained, not repeated','details':parameter_details}
result['status']='all_current_main_release_checks_passed; final_artifact_review_pending'
destination=args.output
if destination.exists() and json.loads(destination.read_text()).get('final_release_passed') is True:
    destination=destination.with_name(destination.stem+'_recheck.json')
destination.parent.mkdir(parents=True,exist_ok=True)
destination.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
