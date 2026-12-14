"""Build and verify a local overlay without refreshing any parent or trial."""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
if __package__:
    from .check_closure21 import ROOT,M,N,OUT,read,need,load,sha
else:
    from check_closure21 import ROOT,M,N,OUT,read,need,load,sha

PARENT=OUT/'ReviseWAM-2.1-development.zip'
BASE_SHA='60cedf95122cde0242bb13e23592b510db37e6bf542c686d62138939f949da79'
DEST=N/'ReviseWAM-2.1-closure.zip'
BASE='e2444081d77e7239e0b6190edc28af700a385777'

def verify_parent():
    need(sha(PARENT)==BASE_SHA,'Changed original archive')
    with ZipFile(PARENT) as z:
        d=json.loads(z.read('REVISION21.json'))
    need(d['base']==BASE and len(d['files'])==549,'Wrong base')
    for k,h in d['files'].items():
        need(sha(ROOT/k)==h,'Changed parent '+k)
    return set(d['files'])

def additional():
    paths=[*M.rglob('*'),*(ROOT/'plans').glob('revision-v21-closure*.json'),
           *(ROOT/'training/revision_v21_closure').glob('*.py'),*(ROOT/'handoff').glob('*closure*21.py')]
    selected={str(p.relative_to(ROOT)) for p in paths if p.is_file()}
    for j in M.glob('*.json'):
        for k,h in load(j).get('sources',{}).items():
            need(ROOT in (ROOT/k).resolve().parents and sha(ROOT/k)==h,'Source drift '+k)
            if not k.startswith('outputs/'):
                selected.add(k)
    return selected

def review_examples():
    vis=read('A1-visibility')
    table={r['slot']:r for r in read('A1-predictions')['rows']}
    retained=set()
    for x in vis['rows']:
        i=x['slot']
        goal=tuple(x['goal'])
        if goal in retained:continue
        retained.add(goal)
        d=OUT/'slots'/i
        need(sha(d/'seal.json')==table[i]['seal'],'Changed archived seal')
        for v in ('wrist','workspace'):
            need(sha(M/'archive-views'/f'{i}-{v}.png')==load(d/'seal.json')[f'arrival-{v}.png'],'Edited frame')
    need(len(retained)==7,'Missing archived goal')
    live=load(M/'examples/links.json')
    attempts={a['id']:a['seal'] for a in read('A2-predictions')['attempts']}
    need(set(live)=={'occluded','outside','out_of_range','earliest'},'Missing examples')
    for example in live.values():
        i=example['slot']
        d=M/'examples'/i
        need(sha(d/'seal.json')==attempts[i]==example['seal'],'Detached example')
        seal=load(d/'seal.json')
        need(all(sha(d/f)==seal[f] for f in example['frames']),'Altered picture')

def check_paths(tree):
    for f in (tree/M.relative_to(ROOT)).glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            name=link.split('#')[0]
            if name and not name.startswith(('http:','https:')):
                need((f.parent/name).is_file(),f'Missing link {name}')

def pack():
    need(not DEST.exists() and not DEST.with_suffix('.zip.sha256').exists(),'Archive already exists')
    paths=verify_parent() | additional()
    review_examples()
    with tempfile.TemporaryDirectory(prefix='closure-verify-') as tmp:
        tree=Path(tmp)/'unpacked'
        zfile=Path(tmp)/DEST.name
        manifest={}
        with ZipFile(zfile,'x',compression=ZIP_DEFLATED,compresslevel=5) as z:
            for k in sorted(paths):
                need(ROOT in (ROOT/k).resolve().parents,'Foreign file')
                b=(ROOT/k).read_bytes()
                manifest[k]=hashlib.sha256(b).hexdigest()
                z.writestr(k,b)
            z.writestr('CLOSURE21.json',json.dumps(dict(base=BASE,parent=BASE_SHA,files=manifest,
                       start=str(M.relative_to(ROOT)/'README.md'),scope='Source and evidence overlay. No simulator, model bundles or raw sensor corpus.'),indent=2))
        with ZipFile(zfile) as z:z.extractall(tree)
        for k,h in manifest.items():need(sha(tree/k)==h,'Archive mismatch')
        check_paths(tree)
        for script in ('check_v21','check_feedback21','check_extension21','check_closure21','check_closure_evidence21'):
            subprocess.run([sys.executable,'-B','handoff/'+script+'.py'],check=True,cwd=tree,
                           env={'PYTHONDONTWRITEBYTECODE':'1'})
        with DEST.open('xb') as f:f.write(zfile.read_bytes())
        with DEST.with_suffix('.zip.sha256').open('x') as f:f.write(sha(DEST)+'  '+DEST.name+'\n')
        print('Verified overlay',len(paths),sha(DEST))

if __name__=='__main__':
    pack()
