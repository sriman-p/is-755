#!/usr/bin/env python3
"""Run all frozen method/seed fits in bounded parallel jobs, without external scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from is755_motion.models import MODEL_NAMES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/processed/womd_final_train.npz')
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/final')
    p.add_argument('--models',nargs='+',choices=MODEL_NAMES,default=[n for n in MODEL_NAMES if n not in ('cv','ca')])
    p.add_argument('--epochs',type=int,default=18);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--parallel',type=int,default=3);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--ablation',choices=['none','no_neighbors','no_maps','no_context'],default='none')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if len(set(a.models))!=len(a.models) or len(set(a.seeds))!=len(a.seeds):p.error('Duplicate model/seed jobs are forbidden')
    if min(a.epochs,a.batch_size,a.parallel)<1:p.error('Epochs, batch size, and parallel jobs must be positive')
    if any(s<0 or s>=2**32 for s in a.seeds):p.error('Seeds must be uint32 values')
    logs=a.output/'logs';logs.mkdir(exist_ok=True)
    jobs=[(name,seed) for name in a.models if name not in ('cv','ca') for seed in a.seeds]
    started=time.time()
    def fit(job):
        name,seed=job
        command=[sys.executable,str(ROOT/'scripts/run_final_experiments.py'),'--phase','train','--data',str(a.data),
                 '--output',str(a.output),'--models',name,'--seeds',str(seed),'--epochs',str(a.epochs),
                 '--batch-size',str(a.batch_size),'--threads','2','--ablation',a.ablation]
        logfile=logs/f'{name}_seed{seed}_{a.ablation}.log'
        with logfile.open('a') as stream:
            result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{name} seed{seed} failed; inspect {logfile}')
        status=a.output/'runs'/f'{name}_seed{seed}_{a.ablation}'/'complete.json'
        return json.loads(status.read_text())
    completed=[]
    with ThreadPoolExecutor(max_workers=a.parallel) as executor:
        futures={executor.submit(fit,job):job for job in jobs}
        for future in as_completed(futures):
            item=future.result();completed.append(item)
            print(f'COMPLETED {len(completed)}/{len(jobs)} {item["model"]} seed{item["seed"]} val={item["validation_score"]:.4f}',flush=True)
    record=dict(fits=completed,elapsed_seconds=time.time()-started,external_scores_opened=False,
        note='Fit/tune only. Architecture and modelselection frozen before separate external evaluation.')
    name='training_complete.json' if a.ablation=='none' else f'training_complete_{a.ablation}.json'
    (a.output/name).write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'fits':len(completed),'seconds':record['elapsed_seconds'],'external_scores_opened':False},indent=2))


if __name__=='__main__':main()
