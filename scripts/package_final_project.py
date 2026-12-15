#!/usr/bin/env python3
"""Release only a complete final study, retaining registered data outside ZIP."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import nbformat
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_final_experiments import verify_completed_run,current_code_hashes


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    base=ROOT/'artifacts/final'
    main_fits=json.loads((base/'training_complete.json').read_text())['fits']
    extra=json.loads((base/'ablations/training_complete.json').read_text())['fits']
    if len(main_fits)!=36 or len(extra)!=15:raise ValueError('All51neural fits required for final release')
    statuses=list((base/'runs').glob('*/complete.json'))+list((base/'ablations').glob('*/runs/*/complete.json'))
    if len(statuses)!=51:raise ValueError('Unexpected fit inventory')
    for path in statuses:
        _,config=verify_completed_run(path.parent)
        if config['code_sha256']!=current_code_hashes():raise ValueError('Fit code changed')
    report=ROOT/'output/pdf/IS755_Final_Project_Report.pdf'
    reader=PdfReader(report)
    if len(reader.pages)<10:raise ValueError('Final report appears incomplete')
    notebook=ROOT/'notebooks/IS755_Final_Project.ipynb'
    book=nbformat.read(notebook,as_version=4);nbformat.validate(book)
    code=[c for c in book.cells if c.cell_type=='code']
    if not code or any(c.execution_count is None for c in code):raise ValueError('Final notebook not fully executed')
    if any(o.output_type=='error' for c in code for o in c.outputs):raise ValueError('Notebook contains errors')
    deck=json.loads((ROOT/'output/presentation/final_artifact.json').read_text())
    if deck.get('slide_count')!=18 or deck.get('saved') is not True or deck.get('visually_reviewed') is not True:
        raise ValueError('Saved18-slide presentation must pass visual review')
    for name in ['docs/final_release_review.md','artifacts/final/analysis/statistical_comparisons.json',
                 'artifacts/final/analysis/ablation_comparison.json','artifacts/final/external/runtime.json',
                 'artifacts/final/external/example_diagnostic.json']:
        if not (ROOT/name).is_file():raise FileNotFoundError(name)
    audit=json.loads((base/'analysis/final_release_independent_audit.json').read_text())
    if audit.get('final_release_passed') is not True:raise ValueError('Independent final-release review has not passed')
    for name,expected in audit.get('reviewed_artifact_sha256',{}).items():
        path=Path(name)
        if not path.is_absolute():path=ROOT/path
        if digest(path)!=expected:raise ValueError(f'An independently reviewed artifact changed: {name}')
    summary=json.loads((base/'external/summary.json').read_text())
    if len(summary['by_gap'])!=56:raise ValueError('Need14methods x4gaps')
    completion=dict(status='complete_against_available_proposal_and_visible_feedback',main_methods=14,
        main_neural_fits=36,retrained_ablation_fits=15,report_pages=len(reader.pages),presentation_slides=18,
        executed_notebook_cells=len(code),registered_data_cache_retained=True,
        limits='Unreleased final rubric and collapsed professor comment cannot be verified; scientific limitations remain explicit.',
        source_code_sha256=current_code_hashes(),report_sha256=digest(report),notebook_sha256=digest(notebook))
    (base/'completion.json').write_text(json.dumps(completion,indent=2)+'\n')
    files=[]
    folders=['src','scripts','tests','docs','notebooks','artifacts/final','output/pdf','output/figures','output/demo','output/models','output/presentation']
    for name in folders:
        for path in (ROOT/name).rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or path.suffix in ('.pyc','.zip'):continue
            if path.name.startswith(('preview','cover_')) or 'Midterm' in path.name or 'ProjectProposal' in path.name:continue
            if path.name in ('IS755_Project.ipynb','midterm_report.md','final_independent_review.md'):continue
            files.append(path)
    for name in ['README.md','pyproject.toml','requirements-lock.txt','.gitignore','data/README.md']:
        files.append(ROOT/name)
    files.extend((ROOT/'data/processed').glob('womd_final*.manifest.json'))
    files.extend((ROOT/'data/processed').glob('womd_final*.sources.csv'))
    files.extend((ROOT/'data/processed').glob('womd_final*.overlap.json'))
    for path in (ROOT/'artifacts').glob('*.json'):
        if path.name not in ('womd_access_status.json','womd_initial_record_inventory.json'):files.append(path)
    files.append(ROOT/'data/processed/synthetic.npz')
    # Earlier pilot results are retained only as summarized development evidence.
    for folder in ['artifacts/womd_pilot','artifacts/synthetic']:
        for name in ['summary.json','config.json','metrics.csv']:
            path=ROOT/folder/name
            if path.exists():files.append(path)
    files=sorted(set(files))
    inventory=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=digest(p)) for p in files]
    destination=ROOT/'output/IS755_Final_Project_Package.zip'
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in files:archive.write(path,arcname='IS755_Final_Project/'+str(path.relative_to(ROOT)))
        archive.writestr('IS755_Final_Project/PACKAGE_MANIFEST.json',json.dumps(inventory,indent=2)+'\n')
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:raise ValueError('ZIP verification failed')
        if any('/data/registered/' in n or '/.venv/' in n or 'application_default_credentials' in n for n in archive.namelist()):
            raise ValueError('Private environment/raw cache must remain separate')
    destination.with_suffix('.zip.sha256').write_text(digest(destination)+'  '+destination.name+'\n')
    print(json.dumps(dict(package=str(destination),bytes=destination.stat().st_size,files=len(files),completion=completion),indent=2))


if __name__=='__main__':main()
