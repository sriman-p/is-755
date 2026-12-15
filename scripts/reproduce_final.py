#!/usr/bin/env python3
"""Verify the cached final project, or reproduce all fits in a separate directory.

Default mode performs integrity/tests only. --train explicitly starts the full
36+15 fit workflow and sealed external evaluation in --output, preserving the
original delivered experiment. Raw downloads use existing authorized ADC only.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


def verify_delivered_fits():
    """Check portable fit evidence without requiring registered arrays."""
    from run_final_experiments import verify_completed_run,current_code_hashes
    base=ROOT/'artifacts/final'
    main=list((base/'runs').glob('*/complete.json'))
    controls=list((base/'ablations').glob('*/runs/*/complete.json'))
    if len(main)!=36 or len(controls)!=15:
        raise ValueError('The complete delivered study requires 36 main and 15 control fit records')
    expected_code=current_code_hashes()
    for path in main+controls:
        _,config=verify_completed_run(path.parent)
        if config['code_sha256']!=expected_code:
            raise ValueError(f'Delivered model source changed: {path.parent}')
    print('Verified 51 delivered checkpoint/configuration/CSV fingerprints against current frozen model source.')


def command(script,*args):
    subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,args)],check=True,cwd=ROOT)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',action='store_true',help='Run the full experiment; default only verifies existing evidence')
    p.add_argument('--restore-data',action='store_true',help='Fetch missing exact sources and rebuild absent immutable arrays')
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/reproduced_final')
    a=p.parse_args()
    if a.restore_data:
        command('fetch_final_sources.py');command('fetch_pilot_sources.py');command('fetch_fixtures.py')
        primary=ROOT/'data/processed/womd_final_train.npz'
        if not primary.exists():command('prepare_final_data.py')
        wide=ROOT/'data/processed/womd_final_context16_64_train.npz'
        if not wide.exists():command('prepare_final_data.py','--output-prefix','data/processed/womd_final_context16_64','--neighbor-cap',16,'--map-point-cap',64)
        for neighbors,maps in [(16,32),(8,64)]:
            prefix=f'data/processed/womd_final_context{neighbors}_{maps}'
            if not (ROOT/(prefix+'_train.npz')).exists():
                command('derive_context_variant.py','--output-prefix',prefix,'--neighbor-cap',neighbors,'--map-point-cap',maps)
        command('audit_development_overlap.py');command('audit_final_data.py')
    if not (ROOT/'data/raw/motion_data_one_scenario.tfrecord').exists():command('fetch_fixtures.py')
    if not (ROOT/'data/processed/synthetic.npz').exists():command('generate_synthetic.py')
    verify_delivered_fits()
    subprocess.run([sys.executable,'-m','pytest','-q'],check=True,cwd=ROOT)
    if not a.train:
        print('Verification finished. Use --restore-data for a fresh checkout; --train starts the full experiment.');return
    original=(ROOT/'artifacts/final').resolve()
    if a.output.resolve()==original:raise ValueError('Choose a separate output directory to preserve the delivered experiment')
    a.output.mkdir(parents=True,exist_ok=True)
    destination=a.output/'protocol.json'
    if not destination.exists():shutil.copy2(original/'protocol.json',destination)
    if not (a.output/'training_complete.json').exists():command('run_final_suite.py','--output',a.output,'--epochs',18,'--batch-size',128,'--parallel',3)
    if not (a.output/'selection_frozen.json').exists():command('freeze_final_selection.py','--output',a.output)
    if not (a.output/'ablations/training_complete.json').exists():command('run_final_ablations.py','--output',a.output,'--phase','train','--parallel',3)
    command('run_final_experiments.py','--phase','evaluate','--data','data/processed/womd_final_train.npz',
        '--external-data','data/processed/womd_final_external.npz','--output',a.output)
    command('run_final_ablations.py','--output',a.output,'--phase','evaluate')
    command('final_statistics.py','--results',a.output/'external','--output',a.output/'analysis/statistical_comparisons.json')
    command('summarize_final_ablations.py','--output',a.output)
    print(json.dumps({'reproduced_results':str(a.output.resolve()),'original_preserved':str(original)},indent=2))


if __name__=='__main__':main()
