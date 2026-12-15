#!/usr/bin/env python3
"""Export a representative seed0 checkpoint of the validation-selected family."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_final_experiments import verify_completed_run,current_code_hashes


def main():
    base=ROOT/'artifacts/final';selection=json.loads((base/'selection_frozen.json').read_text())
    name=selection['selected_model'];directory=base/'runs'/f'{name}_seed0_none'
    complete,config=verify_completed_run(directory)
    if config['code_sha256']!=current_code_hashes():raise ValueError('Checkpoint code no longer matches frozen implementation')
    output=ROOT/'output/models';output.mkdir(parents=True,exist_ok=True)
    destination=output/'selected_model_seed0.pt';shutil.copy2(directory/'best.pt',destination)
    generative=name in ('conditional_vae','trajectory_diffusion')
    card=dict(title='IS755 vehicle position reconstruction and trajectory forecasting',model=name,
        checkpoint='selected_model_seed0.pt',seed=0,selected_epoch=complete['selected_epoch'],
        selection='Architecture minimizes mean three-seed tuning utility; seed0 is a fixed representative, not chosen on external scores.',
        validation_score_seed0=complete['validation_score'],mean_validation_utility=selection['mean_validation_score'],
        checkpoint_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),fit_data_sha256=complete['data_sha256'],
        required_code='src/is755_motion; load with build_model(checkpoint[model], hidden=checkpoint[hidden], modes=6)',
        input_shapes=dict(target=['B',41,6],target_valid=['B',41],neighbors=['B',41,8,6],
            neighbors_valid=['B',41,8],maps=['B',32,4],map_valid=['B',32],gap_steps=['B'],relative_times=['B',71]),
        input_features=['x','y','vx','vy','sin_heading','cos_heading'],
        coordinates='Last observed target center and heading; x/y meters, velocity m/s, real timestamp offsets.',
        observations='Exactly21visible target states; missing/invalid states zero with masks. Neighbor prefixes through current hidden step only.',
        forecast_horizon='Indices41..70 after sharedcutoff40, approximately3seconds; gap lengths0,.5,1,2seconds.',
        outputs=dict(reconstruction=['B',20,2],trajectories=['B',6,30,2],logits=['B',6]),
        point_decision_rule='Mean of six unranked fixed samples' if generative else 'Highest-logit complete trajectory',
        sampling='For unranked models pass sample_seed from FinalDataset for per-case hash-fixed noise; no labels required.',
        torch_version=config['torch_version'],device='cpu',
        scope='Offline custom annotation-masking benchmark, not an official challenge reproduction or deployed driving system.',
        limitations=['Data convenience sample and complete-label selection; context limits8neighbors/32lane points.',
            'Mode logits are not demonstrated calibrated probabilities; generative samples are unranked.',
            'No physical-occlusion, online sensing, closed-loop collision, or deployment validation.',
            'The final report describes full repeated-seed results; this single checkpoint is only an inference handoff.'])
    (output/'model_card.json').write_text(json.dumps(card,indent=2)+'\n');print(destination)


if __name__=='__main__':main()
