#!/usr/bin/env python3
"""Retrain five predeclared controls for the validation-selected architecture."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_final_experiments import verify_completed_run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/final')
    p.add_argument('--parallel',type=int,default=3)
    p.add_argument('--phase',choices=['train','evaluate'],required=True)
    a=p.parse_args()
    selection_path=a.output/'selection_frozen.json';selection=json.loads(selection_path.read_text())
    if selection.get('external_scores_opened') is not False:raise ValueError('Selection was not frozen before external evaluation')
    model=selection['selected_model']
    cases=[('no_neighbors','womd_final','no_neighbors'),('no_maps','womd_final','no_maps'),
           ('context16_32','womd_final_context16_32','none'),('context8_64','womd_final_context8_64','none'),
           ('context16_64','womd_final_context16_64','none')]
    base=a.output/'ablations';base.mkdir(exist_ok=True)
    def command(case,seed=None):
        name,prefix,removal=case
        result=[sys.executable,str(ROOT/'scripts/run_final_experiments.py'),'--phase',a.phase,
            '--data',str(ROOT/'data/processed'/f'{prefix}_train.npz'),'--output',str(base/name),
            '--models',model,'--seeds',str(seed)] if seed is not None else [sys.executable,str(ROOT/'scripts/run_final_experiments.py'),
            '--phase','evaluate','--data',str(ROOT/'data/processed'/f'{prefix}_train.npz'),'--output',str(base/name),
            '--models',model,'--seeds','0','1','2','--external-data',str(ROOT/'data/processed'/f'{prefix}_external.npz')]
        return result+['--epochs','18','--batch-size','128','--threads','2','--ablation',removal,'--selection-file',str(selection_path)]
    if a.phase=='train':
        started=time.time();jobs=[(case,s) for case in cases for s in (0,1,2)]
        def fit(job):
            case,seed=job;name,prefix,removal=case
            folder=base/name;folder.mkdir(exist_ok=True)
            with (folder/f'seed{seed}.log').open('a') as stream:
                result=subprocess.run(command(case,seed),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(f'Ablation failed{name}seed{seed}')
            complete,_=verify_completed_run(folder/'runs'/f'{model}_seed{seed}_{removal}')
            return dict(case=name,**complete)
        completed=[]
        with ThreadPoolExecutor(max_workers=a.parallel) as pool:
            for future in as_completed([pool.submit(fit,job) for job in jobs]):
                complete=future.result();completed.append(complete)
                print(f'COMPLETED {len(completed)}/15 {complete["case"]} seed{complete["seed"]}',flush=True)
        (base/'training_complete.json').write_text(json.dumps(dict(fits=completed,selected_model=model,elapsed_seconds=time.time()-started),indent=2)+'\n')
    else:
        # All15mustexist before opening any secondary external predictions.
        for name,prefix,removal in cases:
            for seed in (0,1,2):verify_completed_run(base/name/'runs'/f'{model}_seed{seed}_{removal}')
        for case in cases:subprocess.run(command(case),check=True,cwd=ROOT)


if __name__=='__main__':main()
