#!/usr/bin/env python3
"""Train frozen final families on fit/tune data; open external scores separately.

Each training job owns one method/seed directory, permitting safe parallelism.
The evaluator distinguishes ranked forecasts from unranked generative samples.
No architecture selection is performed on the external partition.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from is755_motion.models import MODEL_NAMES,build_model,constant_velocity,constant_acceleration,training_loss
from run_experiments import TENSOR_FIELDS,load_data,move_batch,write_csv,paired_bootstrap

FINAL_METRICS=('gap_mean_error','gap_end_error','ade_point','fde_point','ade_selected','fde_selected',
               'minade6','minfde6','mean_sample_ade','energy_score','sample_spread')
KINEMATIC=('cv','ca')
MAIN_MODELS=('cv','ca','target_gru','target_map_gru','equal_gru','distance_gru','learned_gru',
             'transformer','scene_attention','tcn_scene','graph_attention','latent_attention','conditional_vae','trajectory_diffusion')


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def current_code_hashes():
    files=sorted((ROOT/'src/is755_motion').glob('*.py'))+[Path(__file__).resolve(),ROOT/'scripts/run_final_suite.py',ROOT/'scripts/run_experiments.py']
    return {str(f.relative_to(ROOT)):sha(f) for f in files}


def training_fingerprint(config):
    keys=('model','seed','ablation','data_sha256','epochs','batch_size','hidden','learning_rate','device','threads','torch_version','code_sha256')
    payload={k:config[k] for k in keys}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_completed_run(directory,expected_config=None):
    directory=Path(directory)
    config=json.loads((directory/'config.json').read_text())
    complete=json.loads((directory/'complete.json').read_text())
    identity=training_fingerprint(config)
    if complete.get('training_fingerprint')!=identity:raise ValueError('Completed run/config fingerprint mismatch')
    if expected_config is not None and training_fingerprint(expected_config)!=identity:raise ValueError('Existing run differs from requested frozen training configuration')
    checkpoint=directory/'best.pt'
    if sha(checkpoint)!=complete.get('checkpoint_sha256'):raise ValueError('Completed checkpoint checksum mismatch')
    for name in ('validation_predictions.csv','training.csv'):
        if sha(directory/name)!=complete.get('output_sha256',{}).get(name):raise ValueError('Completed run output checksum mismatch')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    for key in ('model','seed','ablation','data_sha256'):
        if saved.get(key)!=config[key] or complete.get(key)!=config[key]:raise ValueError(f'Checkpoint provenance mismatch: {key}')
    if saved.get('training_fingerprint')!=identity:raise ValueError('Checkpoint training fingerprint mismatch')
    if saved['hidden']!=config['hidden'] or saved['epoch']!=complete['selected_epoch']:raise ValueError('Checkpoint architecture/selection mismatch')
    return complete,config


def preflight_external(args,fit_arrays,fit_digest):
    """Verify every requested fit and frozen suite before reading external data."""
    verification=json.loads((ROOT/'artifacts/final_data_verification.json').read_text())
    approved={Path(item['path']).name:item['sha256'] for item in verification['datasets']}
    release=json.loads((ROOT/'artifacts/development_overlap_release_gate.json').read_text())
    released={Path(item['path']).name:item['sha256'] for item in release['frozen_final_dataset_hashes']}
    if release.get('release_status')!='cleared' or release.get('matched_final_records_requiring_quarantine'):
        raise ValueError('Development/pilot overlap release gate is not clear')
    if any(released.get(name)!=approved.get(name) for name in ('womd_final_train.npz','womd_final_external.npz')):
        raise ValueError('Development overlap audit is not bound to the frozen final cohort')
    if approved.get(args.data.name)!=fit_digest:raise ValueError('Fit data is not an audited frozen final cohort')
    if len(fit_arrays['target'])!=9004 or int((fit_arrays['split']=='train').sum())!=7132 or int((fit_arrays['split']=='val').sum())!=1872:
        raise ValueError('Final fit/tune cohort counts differ from frozen protocol')
    external_name=args.data.name.replace('_train.npz','_external.npz')
    if args.external_data is None or args.external_data.name!=external_name or approved.get(external_name)!=sha(args.external_data):
        raise ValueError('External data is not the corresponding audited frozen cohort')
    proof=None
    if args.selection_file is None:
        if args.data.name!='womd_final_train.npz':raise ValueError('Main comparison requires the primary8/32context cohort')
        if set(args.models)!=set(MAIN_MODELS) or len(args.models)!=len(MAIN_MODELS) or set(args.seeds)!={0,1,2} or len(args.seeds)!=3 or args.ablation!='none':
            raise ValueError('Main external evaluation requires the complete frozen14-method/three-seed suite')
        proof=json.loads((args.output/'training_complete.json').read_text())
        expected={(m,s) for m in MAIN_MODELS if m not in KINEMATIC for s in (0,1,2)}
        actual={(r['model'],r['seed']) for r in proof['fits']}
        if actual!=expected or len(proof['fits'])!=36 or proof.get('external_scores_opened') is not False:
            raise ValueError('Missing complete sealed36-fit suite proof')
    else:
        selection=json.loads(args.selection_file.read_text())
        if set(args.models)!={selection['selected_model']} or set(args.seeds)!={0,1,2} or len(args.seeds)!=3:
            raise ValueError('Secondary external comparisons require the validation-frozen selected model and all three seeds')
        if selection.get('external_scores_opened') is not False or selection.get('selection_rule')!='minimum mean validation score across three seeds':
            raise ValueError('Selection must be frozen from validation before external scores')
    verified=[]
    for name in args.models:
        if name in KINEMATIC:continue
        for seed in args.seeds:
            directory=args.output/'runs'/f'{name}_seed{seed}_{args.ablation}'
            complete,config=verify_completed_run(directory)
            required=dict(epochs=18,batch_size=128,hidden=48,learning_rate=.001,device='cpu',threads=2)
            if any(config.get(k)!=v for k,v in required.items()):raise ValueError('Final fit does not match the frozen budget/device')
            if config['data_sha256']!=fit_digest or config['code_sha256']!=current_code_hashes():raise ValueError('Final fit data/code differs from current frozen implementation')
            if config['model']!=name or config['seed']!=seed or config['ablation']!=args.ablation:raise ValueError('Requested fit identity mismatch')
            if proof is not None:
                item=next(r for r in proof['fits'] if r['model']==name and r['seed']==seed)
                if item.get('training_fingerprint')!=complete['training_fingerprint'] or item.get('checkpoint_sha256')!=complete['checkpoint_sha256']:
                    raise ValueError('Sealed suite proof does not match verified completed fits')
            verified.append(complete)
    return verified


def assert_prediction_matrix(rows,arrays,models,seeds):
    expected={(m,s,i) for m in models for s in ([seeds[0]] if m in KINEMATIC else seeds) for i in range(len(arrays['target']))}
    found=set()
    for r in rows:
        key=(r['model'],r['seed'],r['row_index'])
        if key in found:raise ValueError('Duplicate external model/seed/target/mask prediction')
        found.add(key);i=r['row_index']
        if r['scenario_id']!=str(arrays['scenario_ids'][i]) or r['target_id']!=str(arrays['target_ids'][i]) or r['gap_seconds']!=float(arrays['gap_steps'][i])/10:
            raise ValueError('External prediction identity mismatch')
    if found!=expected:raise ValueError('Incomplete external model/seed/target/mask prediction matrix')


def strict_primary_contrast(rows):
    selected=[r for r in rows if r['gap_seconds']==1 and r['model'] in ('learned_gru','distance_gru')]
    by_name={name:{(r['scenario_id'],r['target_id'],r['seed']) for r in selected if r['model']==name}
             for name in ('learned_gru','distance_gru')}
    if bool(by_name['learned_gru'])!=bool(by_name['distance_gru']) or (all(by_name.values()) and by_name['learned_gru']!=by_name['distance_gru']):
        raise ValueError('Primary contrast has unmatched target/mask/seed pairs')
    return paired_bootstrap(rows)


class FinalDataset(Dataset):
    def __init__(self,arrays,indices,model_name,seed,ablation='none'):
        self.arrays={key:torch.as_tensor(arrays[key][indices]).float() for key in TENSOR_FIELDS}
        if 'relative_times' in arrays:self.arrays['relative_times']=torch.as_tensor(arrays['relative_times'][indices]).float()
        self.indices=np.asarray(indices)
        self.ablation=ablation
        seeds=[]
        for i in indices:
            text=f"{model_name}:{seed}:{arrays['scenario_ids'][i]}:{arrays['target_ids'][i]}:{arrays['gap_steps'][i]}"
            seeds.append(int(hashlib.sha256(text.encode()).hexdigest()[:15],16))
        self.sample_seeds=torch.tensor(seeds,dtype=torch.int64)

    def __len__(self):return len(self.indices)

    def __getitem__(self,index):
        out={k:v[index] for k,v in self.arrays.items()}
        out['row_index']=int(self.indices[index]);out['sample_seed']=self.sample_seeds[index]
        if self.ablation in ('no_neighbors','no_context'):
            out['neighbors']=torch.zeros_like(out['neighbors']);out['neighbors_valid']=torch.zeros_like(out['neighbors_valid'])
        if self.ablation in ('no_maps','no_context'):
            out['maps']=torch.zeros_like(out['maps']);out['map_valid']=torch.zeros_like(out['map_valid'])
        return out


def weighted_mean(values,weights=None):
    x=np.asarray(values,float)
    valid=np.isfinite(x)
    if not valid.any():return None
    if weights is None:return float(x[valid].mean())
    w=np.asarray(weights,float)
    return float(np.average(x[valid],weights=w[valid]))


@torch.no_grad()
def evaluate(model,loader,arrays,device,model_name,seed,ablation='none'):
    if model is not None:model.eval()
    rows=[]
    for batch in loader:
        batch=move_batch(batch,device)
        if model is None:out=(constant_acceleration if model_name=='ca' else constant_velocity)(batch)
        else:out=model(batch)
        paths=out['trajectories'];truth=batch['future'];b,k,t,_=paths.shape
        ranked=model is None or getattr(model,'ranked_modes',True)
        probs=torch.softmax(out['logits'],-1) if ranked else torch.full_like(out['logits'],1/k)
        chosen=out['logits'].argmax(-1) if ranked else torch.zeros(b,device=paths.device,dtype=torch.long)
        arange=torch.arange(b,device=paths.device)
        selected=paths[arange,chosen]
        point=selected if ranked else paths.mean(1)
        errors=(paths-truth[:,None]).norm(dim=-1)
        point_error=(point-truth).norm(dim=-1)
        selected_error=(selected-truth).norm(dim=-1)
        gap_error=(out['reconstruction']-batch['reconstruction']).norm(dim=-1)
        mask=batch['reconstruction_valid'];gap=batch['gap_steps'].long()
        gmean=(gap_error*mask).sum(-1)/mask.sum(-1).clamp_min(1)
        gend=gap_error[arange,(gap-1).clamp_min(0)]
        # Energy score uses complete-trajectory Euclidean norm /sqrt30.
        # It scores the finite discrete forecast, not an estimated true density.
        flat=paths.flatten(2)/math.sqrt(t)
        actual=truth.flatten(1)/math.sqrt(t)
        to_truth=(flat-actual[:,None]).norm(dim=-1)
        between=torch.cdist(flat,flat)
        es=(probs*to_truth).sum(-1)-.5*(probs[:,:,None]*probs[:,None,:]*between).sum((1,2))
        spread=(paths-paths.mean(1,keepdim=True)).square().sum(-1).mean((1,2)).sqrt()
        measures=dict(gap_mean_error=gmean,gap_end_error=gend,ade_point=point_error.mean(-1),fde_point=point_error[:,-1],
            ade_selected=selected_error.mean(-1),fde_selected=selected_error[:,-1],minade6=errors.mean(-1).min(1).values,
            minfde6=errors[:,:,-1].min(1).values,mean_sample_ade=errors.mean((1,2)),energy_score=es,sample_spread=spread)
        if any(not torch.isfinite(v).all() for v in measures.values()):raise RuntimeError('Nonfinite evaluation metric')
        values={key:v.cpu().numpy() for key,v in measures.items()}
        for j,index in enumerate(batch['row_index'].cpu().tolist()):
            speed=float(arrays.get('speed_at_index20',np.linalg.norm(arrays['anchor_velocity'],axis=-1))[index])
            future=arrays['future'][index]
            duration=float(arrays['relative_times'][index,70]-arrays['relative_times'][index,65]) if 'relative_times' in arrays else .5
            final_speed=float(np.linalg.norm(future[-1]-future[-6])/duration)
            direction=future[-1]-future[0]
            angle=abs(float(np.arctan2(direction[1],direction[0])))
            motion='slow_or_stationary' if speed<1 else 'braking' if final_speed<speed-2 else 'turning' if angle>np.deg2rad(15) else 'other_moving'
            n=int(arrays['neighbors_valid'][index,40].sum())
            row=dict(model=model_name,seed=seed,ablation=ablation,row_index=index,
                scenario_id=str(arrays['scenario_ids'][index]),target_id=str(arrays['target_ids'][index]),
                group_id=str(arrays['group_ids'][index]),split=str(arrays['split'][index]),
                gap_seconds=float(gap[j].cpu())/10,modes=k,forecast_rule='highest_logit' if ranked else 'mean_of_six_unranked_samples',
                selected_rule='highest_logit' if ranked else 'first_fixed_sample',moving_at_index20=bool(speed>=1),
                speed_at_index20=speed,motion=motion,neighbor_count=n,density='sparse' if n<4 else 'crowded',
                sample_weight=float(arrays.get('sample_weight',np.ones(len(arrays['target'])))[index]))
            row.update({key:(float(v[j]) if row['gap_seconds'] or not key.startswith('gap_') else float('nan')) for key,v in values.items()})
            rows.append(row)
    return rows


def aggregate(rows,fields,weighted=False):
    groups={}
    for row in rows:groups.setdefault(tuple(row[k] for k in fields),[]).append(row)
    output=[]
    for key,group in sorted(groups.items()):
        item=dict(zip(fields,key));weights=[r['sample_weight'] for r in group] if weighted else None
        item.update(examples=len({(r['scenario_id'],r['target_id'],r['gap_seconds']) for r in group}),
            evaluations_including_seeds=len(group),source_groups=len({r['group_id'] for r in group}),seed_count=len({r['seed'] for r in group}),
            weighting='inverse_inclusion_vehicle_sensitivity' if weighted else 'selected_target_cohort')
        item.update({metric:weighted_mean([r[metric] for r in group],weights) for metric in FINAL_METRICS})
        output.append(item)
    return output


def make_summary(rows,runs,scope,require_primary=True):
    return dict(scope=scope,runs=runs,by_seed_gap=aggregate(rows,['model','seed','gap_seconds']),
        by_gap=aggregate(rows,['model','gap_seconds']),by_motion=aggregate(rows,['model','gap_seconds','motion']),
        by_moving=aggregate(rows,['model','gap_seconds','moving_at_index20']),by_density=aggregate(rows,['model','gap_seconds','density']),
        vehicle_weighted_by_gap=aggregate(rows,['model','gap_seconds'],weighted=True),
        primary_paired_contrast=strict_primary_contrast(rows) if require_primary else None,
        metric_notes={'point':'Ranked models use highest-logit trajectory; CVAE/diffusion use mean of six fixed unranked samples.',
        'selected':'First fixed sample for unranked models; do not call highest probability.',
        'oracle':'minade6/minfde6 useK6 for learned methods,K1 for kinematic controls. They may select different complete modes.',
        'energy':'Discrete forecast energy score uses whole-path Euclidean norm/sqrt30, with predicted categorical masses or uniform unranked weights.',
        'weights':'Inverse-inclusion sensitivity estimates eligible-agent weighting within sampled sources; first-shard sampling and common validity selection remain.'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['train','evaluate'],required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--external-data',type=Path)
    p.add_argument('--output',type=Path,default=Path('artifacts/final'))
    p.add_argument('--models',nargs='+',choices=MODEL_NAMES,default=list(MODEL_NAMES))
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--epochs',type=int,default=18);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--hidden',type=int,default=48);p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2)
    p.add_argument('--ablation',choices=['none','no_neighbors','no_maps','no_context'],default='none')
    p.add_argument('--selection-file',type=Path,help='Validation-frozen selection proof for predeclared secondary comparisons')
    a=p.parse_args()
    if len(set(a.models))!=len(a.models) or len(set(a.seeds))!=len(a.seeds):p.error('Duplicate model/seed jobs are forbidden')
    if min(a.epochs,a.batch_size,a.hidden,a.threads)<1 or not math.isfinite(a.learning_rate) or a.learning_rate<=0:p.error('Budgets and learning rate must be positive')
    if any(s<0 or s>=2**32 for s in a.seeds):p.error('Seeds must be uint32 values')
    torch.set_num_threads(a.threads);device=torch.device(a.device)
    arrays=load_data(a.data);digest=sha(a.data)
    splits=arrays['split'].astype(str);train=np.flatnonzero(splits=='train');val=np.flatnonzero(splits=='val')
    if not len(train) or not len(val) or set(splits)!={'train','val'}:p.error('Finalfit data must contain train/val only; externaltest stays separate.')
    a.output.mkdir(parents=True,exist_ok=True)
    if a.phase=='train':
        for name in a.models:
            if name in KINEMATIC:continue
            for seed in a.seeds:
                directory=a.output/'runs'/f'{name}_seed{seed}_{a.ablation}';directory.mkdir(parents=True,exist_ok=True)
                status_path=directory/'complete.json';checkpoint=directory/'best.pt'
                config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
                config.update(model=name,seed=seed,data_sha256=digest,torch_version=torch.__version__,
                    selection_rule='validation mean pointADE + mean gap-end error over nonzero gaps',
                    target_count_train=len(train)//4,target_count_val=len(val)//4,
                    code_sha256=current_code_hashes())
                identity=training_fingerprint(config)
                if status_path.exists():
                    verify_completed_run(directory,config)
                    print(f'SKIP completed {name} seed{seed}',flush=True);continue
                (directory/'config.json').write_text(json.dumps(config,indent=2)+'\n')
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                model=build_model(name,hidden=a.hidden).to(device)
                optimizer=torch.optim.Adam(model.parameters(),lr=a.learning_rate)
                generator=torch.Generator().manual_seed(seed)
                train_loader=DataLoader(FinalDataset(arrays,train,name,seed,a.ablation),batch_size=a.batch_size,shuffle=True,generator=generator)
                val_loader=DataLoader(FinalDataset(arrays,val,name,seed,a.ablation),batch_size=a.batch_size,shuffle=False)
                best=float('inf');best_epoch=0;history=[];started=time.time()
                for epoch in range(1,a.epochs+1):
                    model.train()
                    if hasattr(model,'set_training_progress'):model.set_training_progress(epoch,a.epochs)
                    losses=[];components={}
                    for batch in train_loader:
                        batch=move_batch(batch,device);optimizer.zero_grad(set_to_none=True)
                        if hasattr(model,'training_objective'):loss,parts=model.training_objective(batch)
                        else:loss,parts=training_loss(model(batch),batch)
                        if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite training loss {name}seed{seed}epoch{epoch}')
                        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
                        n=len(batch['target']);losses.append((float(loss.detach()),n))
                        for key,value in parts.items():components.setdefault(key,[]).append((float(value),n))
                    validation=evaluate(model,val_loader,arrays,device,name,seed,a.ablation)
                    point=weighted_mean([r['ade_point'] for r in validation]);gap=weighted_mean([r['gap_end_error'] for r in validation])
                    score=point+(gap or 0)
                    row=dict(epoch=epoch,train_loss=sum(v*n for v,n in losses)/sum(n for _,n in losses),
                        val_ade_point=point,val_gap_end_error=gap,val_score=score,elapsed_seconds=time.time()-started)
                    row.update({key:sum(v*n for v,n in values)/sum(n for _,n in values) for key,values in components.items()})
                    history.append(row)
                    if score<best:
                        best,best_epoch=score,epoch
                        torch.save(dict(state_dict=model.state_dict(),model=name,hidden=a.hidden,modes=6,seed=seed,
                            epoch=epoch,validation_score=score,data_sha256=digest,ablation=a.ablation,training_fingerprint=identity),checkpoint)
                    write_csv(directory/'training.csv',history)
                    print(f'{name} seed={seed} epoch={epoch}/{a.epochs} loss={row["train_loss"]:.4f} val={score:.4f}',flush=True)
                saved=torch.load(checkpoint,map_location=device,weights_only=True);model.load_state_dict(saved['state_dict'])
                valrows=evaluate(model,val_loader,arrays,device,name,seed,a.ablation)
                write_csv(directory/'validation_predictions.csv',valrows)
                complete=dict(model=name,seed=seed,ablation=a.ablation,data_sha256=digest,epochs_budget=a.epochs,
                    selected_epoch=best_epoch,validation_score=best,elapsed_seconds=time.time()-started,
                    parameters_allocated=sum(p.numel() for p in model.parameters()),checkpoint=str(checkpoint.resolve()))
                complete.update(training_fingerprint=identity,checkpoint_sha256=sha(checkpoint),
                    output_sha256={name:sha(directory/name) for name in ('validation_predictions.csv','training.csv')})
                status_path.write_text(json.dumps(complete,indent=2)+'\n')
        return
    if a.external_data is None:p.error('--external-data required for the separate evaluation phase')
    preflight_external(a,arrays,digest)
    external=load_data(a.external_data)
    if set(external['split'].astype(str))!={'test'}:p.error('External data must be whollytest')
    if set(arrays['group_ids'])&set(external['group_ids']):raise ValueError('Cross-split sourcegroup overlap')
    if set(arrays['scenario_ids'])&set(external['scenario_ids']):raise ValueError('Cross-split Scenario overlap')
    all_rows=[];runs=[];indices=np.arange(len(external['target']))
    for name in a.models:
        for seed in ([a.seeds[0]] if name in KINEMATIC else a.seeds):
            model=None
            if name not in KINEMATIC:
                directory=a.output/'runs'/f'{name}_seed{seed}_{a.ablation}'
                complete,_=verify_completed_run(directory)
                if complete['data_sha256']!=digest:raise ValueError('Checkpoint fitdata mismatch')
                saved=torch.load(directory/'best.pt',map_location=device,weights_only=True)
                model=build_model(name,hidden=saved['hidden'],modes=saved['modes']).to(device)
                model.load_state_dict(saved['state_dict']);runs.append(complete)
            loader=DataLoader(FinalDataset(external,indices,name,seed,a.ablation),batch_size=a.batch_size,shuffle=False)
            all_rows.extend(evaluate(model,loader,external,device,name,seed,a.ablation))
            print(f'Evaluated {name} seed{seed}',flush=True)
    destination=a.output/('external' if a.ablation=='none' else f'external_{a.ablation}')
    destination.mkdir(exist_ok=True)
    assert_prediction_matrix(all_rows,external,a.models,a.seeds)
    write_csv(destination/'predictions.csv',all_rows)
    summary=make_summary(all_rows,runs,'Fresh-fit data, officialvalidation excluded from fitting/modelselection, customcutoff40/horizon3s',require_primary=a.selection_file is None)
    summary.update(fit_data_sha256=digest,external_data_sha256=sha(a.external_data))
    (destination/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    write_csv(destination/'metrics.csv',summary['by_seed_gap'])
    print(json.dumps({'rows':len(all_rows),'fits':len(runs),'primary':summary['primary_paired_contrast']},indent=2))


if __name__=='__main__':main()
