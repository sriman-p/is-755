#!/usr/bin/env python3
"""Select one architecture from completed tuning fits before any external score."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_final_experiments import MAIN_MODELS,verify_completed_run,current_code_hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/final')
    a=p.parse_args()
    if (a.output/'external_opened.json').exists():raise ValueError('Cannot alter selection after external scores were opened')
    proof=json.loads((a.output/'training_complete.json').read_text())
    required={(m,s) for m in MAIN_MODELS if m not in ('cv','ca') for s in (0,1,2)}
    if {(r['model'],r['seed']) for r in proof['fits']}!=required or len(proof['fits'])!=36:raise ValueError('Need all36completed fits')
    rows=[]
    for name in MAIN_MODELS:
        if name in ('cv','ca'):continue
        fitted=[]
        for seed in (0,1,2):
            complete,config=verify_completed_run(a.output/'runs'/f'{name}_seed{seed}_none')
            if config['code_sha256']!=current_code_hashes():raise ValueError('Fit code changed before selection')
            fitted.append(complete)
        rows.append(dict(model=name,mean_validation_score=sum(r['validation_score'] for r in fitted)/3,
            fitted_seeds=[0,1,2],selected_epochs=[r['selected_epoch'] for r in fitted]))
    rows.sort(key=lambda x:(x['mean_validation_score'],x['model']))
    record=dict(selected_model=rows[0]['model'],mean_validation_score=rows[0]['mean_validation_score'],
        candidate_scope='12 trainable neural architectures; CV/CA are external reference baselines',
        selection_rule='minimum mean validation score across three seeds',tie_break='lexicographic model name',
        validation_utility='mean pointADE across4gaps plusmean gap-end error acrossnonzero gaps',
        leaderboard=rows,external_scores_opened=False,frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        training_complete_sha256=hashlib.sha256((a.output/'training_complete.json').read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((a.output/'protocol.json').read_bytes()).hexdigest(),
        ablation_cases=['no_neighbors','no_maps','context16_32','context8_64','context16_64'])
    destination=a.output/'selection_frozen.json'
    if destination.exists():
        prior=json.loads(destination.read_text())
        for key in ('selected_model','leaderboard','training_complete_sha256','protocol_sha256'):
            if prior[key]!=record[key]:raise ValueError('An existing frozen selection differs')
        print(destination);return
    with destination.open('x') as stream:json.dump(record,stream,indent=2);stream.write('\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
