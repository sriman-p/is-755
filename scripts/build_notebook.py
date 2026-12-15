#!/usr/bin/env python3
"""Build a runnable, evidence-driven project notebook; does not retrain by default."""
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]
nb=nbf.v4.new_notebook()
md=nbf.v4.new_markdown_cell
code=nbf.v4.new_code_cell
nb.cells=[
md("""# Interaction-Aware Vehicle Position Reconstruction and Trajectory Forecasting under Missing Observations

**IS 755, Team Vision: Vamsi and Sriman. Midterm progress package, November 8, 2026.**

This notebook audits data, explains the implemented methods, and reads measured experiments. The main candidate uses causal prefix attention pooling, a Transformer scene encoder, and a target-state query. GRU weighting ablations and kinematic controls test whether complexity adds value. This is an applied implementation and evaluation study; no research novelty or published-system reproduction is claimed. Read the final report for full experimental limitations.
"""),
code("""from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import torch
ROOT = Path.cwd()
if ROOT.name == 'notebooks': ROOT = ROOT.parent
assert (ROOT/'src/is755_motion').is_dir(), 'Run from the project root or notebooks folder.'
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
from run_experiments import load_data
from is755_motion.models import MODEL_NAMES, build_model
print('Python:',sys.version.split()[0], 'PyTorch:',torch.__version__)
print('Project:',ROOT)
"""),
md("""## Frozen task

All indices are zero-based and inclusive. Each target has 21 observed states over approximately 2 seconds. Every forecast begins after the same cutoff, index 40, and covers indices 41–70 (approximately 3 seconds). Real timestamp offsets drive integration.

| Gap | Observed history | Hidden positions |
|---|---|---|
| 0 s | 20–40 | None |
| 0.5 s | 15–35 | 36–40 |
| 1 s | 10–30 | 31–40 |
| 2 s | 0–20 | 21–40 |

Centering, heading rotation, map selection, and frozen neighbor IDs use the **last observed** target state. Only annotation prefixes available at each reconstruction step enter the model. Artificial masks do not establish physical occlusion.
"""),
md("""## Official data acquisition

Raw registered data stays in `data/registered/`, separate from the source archive. The normal Google client keeps credentials outside the project. The download manifest records official object names, byte sizes, and local hashes. An initial first-four-shard pilot uses original `training_20s` records; the separately downloaded official 9-second validation shard remains reserved.

To acquire additional files with an authorized account:

```bash
python scripts/download_womd.py --adc --download --max-gib 15 --manifest artifacts/womd_download.json
```

The repository fixtures are available through `python scripts/fetch_fixtures.py`; they are software checks and cannot replace a training dataset.
"""),
code("""download = json.loads((ROOT/'artifacts/womd_authenticated_download.json').read_text())
print('Verified completed files:', len(download.get('files',[])))
print('Completed data GiB:', round(download.get('bytes_downloaded',0)/1024**3,3))
print('Download status at saved snapshot:', download.get('status'))
pd.DataFrame(download.get('files',[]))[['object','bytes','sha256']].head()
"""),
code("""data_path=ROOT/'data/processed/womd_pilot.npz'
assert data_path.exists(), 'Prepare the registered pilot as described in data/README.md.'
arrays=load_data(data_path)
manifest=json.loads(data_path.with_suffix('.manifest.json').read_text())
counts=[]
for split in ['train','val','test']:
    mask=arrays['split']==split
    counts.append({'split':split,'source_records':len(np.unique(arrays['group_ids'][mask])),
                   'target_vehicles':int(mask.sum()/4),'masked_examples':int(mask.sum())})
pd.DataFrame(counts)
"""),
code("""groups={s:set(arrays['group_ids'][arrays['split']==s]) for s in ['train','val','test']}
assert groups['train'].isdisjoint(groups['val'])
assert groups['train'].isdisjoint(groups['test'])
assert groups['val'].isdisjoint(groups['test'])
assert (arrays['target'][~arrays['target_valid']] == 0).all()
assert (arrays['neighbors'][~arrays['neighbors_valid']] == 0).all()
print('Split groups are disjoint and hidden/invalid inputs are zero.')
print('Source-record dependence beyond these group IDs remains a study limitation.')
"""),
md("""## Methods and controls

`scene_attention` is the main candidate. Motion observations receive pointwise embeddings and prefix-only temporal attention pooling. A scene Transformer combines target, neighbor, and static lane tokens. A target query contains the current estimate and elapsed observation age. Acceleration updates propagate the missing positions using actual time intervals. A shared-shape decoder emits six future paths and logits. Attention weights over contextualized token slots do not identify causal influences.

The controls are constant velocity, constant acceleration, pure target GRU, target-plus-map GRU, and equal/distance/learned neighbor-weight GRUs. `transformer` is an additional hybrid target-history encoder sensitivity check. Encoder capacities differ; allocated and loss-connected parameter counts are reported explicitly. Kinematic methods emit one path and learned methods six, so compare top-ranked ADE/FDE for a common decision rule and label oracle metrics with K.

The primary frozen weighting contrast is **learned GRU minus distance GRU gap-end error at a 1-second gap**, paired by target/mask and averaged over matching seed sets. It does not establish a scene-attention superiority claim.
"""),
code("""model_inventory=[]
for name in MODEL_NAMES:
    if name in ['cv','ca']: model_inventory.append({'model':name,'modes':1,'allocated_parameters':0})
    else:
        model=build_model(name)
        model_inventory.append({'model':name,'modes':6,'allocated_parameters':sum(p.numel() for p in model.parameters())})
pd.DataFrame(model_inventory)
"""),
md("""## Reproducing the experiment

The commands below train on fixed source splits, select checkpoints on validation data, and evaluate test data. The published run settings live in the saved `config.json`. Retraining is opt-in because it overwrites experiment outputs if the same destination is chosen.
"""),
code("""RUN_TRAINING=False
if RUN_TRAINING:
    import subprocess
    subprocess.run([sys.executable,str(ROOT/'scripts/run_experiments.py'),
        '--data',str(data_path),'--output',str(ROOT/'artifacts/womd_reproduced'),
        '--epochs','12','--seeds','0','1','2','--threads','2'],check=True,cwd=ROOT)
else:
    print('Reading saved results. Set RUN_TRAINING=True to run a separate reproduction.')
"""),
code("""result_dir=ROOT/'artifacts/womd_pilot'
summary=json.loads((result_dir/'summary.json').read_text())
measurements=pd.read_csv(result_dir/'predictions.csv')
at1=measurements[measurements.gap_seconds==1]
by_seed=at1.groupby(['model','seed'])[['gap_mean_error','gap_end_error','ade_top1','fde_top1','minade6','minfde6']].mean()
by_seed.groupby('model').agg(['mean','std']).round(3)
"""),
code("""contrast=summary['primary_paired_contrast']
print(json.dumps(contrast,indent=2))
print('Negative difference favors learned weighting. Intervals condition on this pilot and fitted seeds.')
print('Independent examples are targets/masks within source records; seed repeats do not increase the data sample size.')
"""),
code("""from IPython.display import display, Image
for name in ['real_comparison.png','real_example.png']:
    path=ROOT/'output/figures'/name
    if path.exists(): display(Image(filename=str(path)))
"""),
md("""## Scientific limits and remaining work

The pilot is a small convenience sample with one early cutoff per original 20-second record, a valid-0-to-70 target cohort, at most two hash-selected targets per source, eight neighbors, and 32 lane points. Record IDs enforce separation of derived examples but do not prove all records are independent. The task uses offline annotation availability, not measured sensor occlusion. Check subgroup sizes, stationary dominance, and truncation before extending conclusions.

Expand the frozen cohort from the cached data, audit source dependence, compare additional budgets/caps, and analyze prediction failures before final reporting. The synthetic run is an engineering stress test with correlated motion constructed by its generator, and its results remain separate.

The professor-feedback traceability, independent claim review, and method review are in `docs/`. The proposal assigns Sriman data/baselines/evaluation and Vamsi model/related-work responsibilities, with shared cross-review and verification.
""")]
nb.metadata.update(kernelspec={"display_name":"IS755 project","language":"python","name":"python3"},language_info={"name":"python","version":"3.15"})
out=ROOT/'notebooks/IS755_Project.ipynb';out.parent.mkdir(exist_ok=True)
nbf.write(nb,out);print(out)
