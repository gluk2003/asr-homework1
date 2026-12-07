"""Упаковывает результаты без полного датасета, checkpoint-ов и учётных данных."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
import shutil
ROOT=Path(__file__).resolve().parent
samples=ROOT/'samples';samples.mkdir(exist_ok=True)
for model in ['general','expert']:
    for domain in ['all','short']:
        path=ROOT/f'evaluation/{model}_{domain}/examples.json'
        if not path.exists(): continue
        obj=json.loads(path.read_text())
        for row in obj['best'][:2]+obj['worst'][-2:]:
            source=Path(row['audio_filepath']);target=samples/source.name
            if not target.exists(): shutil.copy2(source,target)
include=[]
for p in ROOT.rglob('*'):
    if not p.is_file(): continue
    rel=p.relative_to(ROOT)
    if p.name == 'bootstrap.py': continue
    if any(part in ['.git','.venv','__pycache__','.pytest_cache','checkpoints','audio'] for part in rel.parts): continue
    if p.name == '.env' or p.name.startswith('.env.') or p.suffix == '.cookies': continue
    if any(part.startswith('smoke_failed') for part in rel.parts): continue
    if p.suffix in ['.nemo','.ckpt','.zip','.pid']: continue
    if p.suffix=='.log': continue
    if rel.parts[0]=='runs' and 'smoke' in rel.parts: continue
    include.append(p)
with ZipFile(ROOT/'results_bundle.zip','w',ZIP_DEFLATED) as z:
    for p in include: z.write(p,p.relative_to(ROOT))
print('Files',len(include),'bytes',(ROOT/'results_bundle.zip').stat().st_size)
