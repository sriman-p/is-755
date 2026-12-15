#!/usr/bin/env python3
"""Bundle source, reports, checkpoints and evidence; keep licensed data cached locally."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    summary=json.loads((ROOT/'artifacts/womd_pilot/summary.json').read_text())
    if len(summary['runs'])!=21:raise ValueError('The completed three-seed experiment is required.')
    required=['output/pdf/IS755_Midterm_Progress_Report.pdf','notebooks/IS755_Project.ipynb','docs/final_independent_review.md']
    for name in required:
        if not (ROOT/name).is_file():raise FileNotFoundError(name)
    files=[]
    for folder in ['src','scripts','tests','docs','notebooks','output/pdf','output/figures',
                   'artifacts/womd_pilot','artifacts/synthetic','artifacts/fixtures']:
        for path in (ROOT/folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix not in ('.pyc','.zip'):
                files.append(path)
    for name in ['README.md','pyproject.toml','requirements-lock.txt','.gitignore','data/README.md']:
        files.append(ROOT/name)
    # Dataset manifests identify the licensed local sources; raw/processed real
    # trajectories stay in the original workspace and are never copied here.
    files+=list((ROOT/'data/processed').glob('*.manifest.json'))
    files+=list((ROOT/'data/processed').glob('*.sources.csv'))
    files.append(ROOT/'data/processed/synthetic.npz')
    for path in (ROOT/'artifacts').glob('*.json'):
        if 'access_status' not in path.name:files.append(path)
    for name in ['womd_pilot_training.log','synthetic_training.log','synthetic_map_training.log','scene_attention_training.log']:
        path=ROOT/'artifacts'/name
        if path.exists():files.append(path)
    files=sorted(set(files))
    manifest=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,
               'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
    destination=ROOT/'output/IS755_Midterm_Project_Package.zip'
    destination.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in files:z.write(path,arcname='IS755_Project/'+str(path.relative_to(ROOT)))
        z.writestr('IS755_Project/PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(destination) as z:
        if z.testzip() is not None:raise ValueError('Corrupt archive')
        if any('/data/registered/' in x or '/.venv/' in x or '/application_default_credentials' in x for x in z.namelist()):
            raise ValueError('Private environment content in archive')
    checksum=hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix('.zip.sha256').write_text(checksum+'  '+destination.name+'\n')
    print(json.dumps({'archive':str(destination),'files':len(manifest),'bytes':destination.stat().st_size,'sha256':checksum,'registered_cache_preserved':str(ROOT/'data/registered')},indent=2))


if __name__=='__main__':main()
