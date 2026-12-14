"""Package the exact parent and the separate development additions, locally."""
from pathlib import Path
import hashlib,json,tempfile,subprocess,sys,re
from zipfile import ZipFile,ZIP_DEFLATED
if __package__:
    from .check_repairs21 import ROOT,O,R,sha,need,load
else:
    from check_repairs21 import ROOT,O,R,sha,need,load

PARENT=ROOT/'outputs/revision-v21-closure-20261214/ReviseWAM-2.1-closure.zip'
DEST=O/'ReviseWAM-2.1-repairs.zip'
def package():
    need(sha(PARENT)=='838ae0d701385e8e9d73488fe8918a7782b84f1d1317699af62a81755e8774be','Parent drift')
    with ZipFile(PARENT) as z:p=json.loads(z.read('CLOSURE21.json'))
    for k,h in p['files'].items():need(sha(ROOT/k)==h,'Parent changed '+k)
    files=set(p['files'])
    for g in ('plans/revision-v21-repair*.json','plans/revision-v21-partial.json',
            'training/revision_v21_repair/*.py','handoff/*repairs21.py'):
        files.update(str(k.relative_to(ROOT)) for k in ROOT.glob(g))
    files.update(str(k.relative_to(ROOT)) for k in R.rglob('*') if k.is_file())
    for f in R.glob('*-authority.json'):
        files.update(k for k in load(f)['sources'] if not k.startswith('outputs/'))
    with tempfile.TemporaryDirectory(prefix='rw-repairs-') as tmp:
        out=Path(tmp)/DEST.name
        tree=Path(tmp)/'clean'
        manifest={}
        with ZipFile(out,'x',compression=ZIP_DEFLATED,compresslevel=4) as z:
            for k in sorted(files):
                need(ROOT in (ROOT/k).resolve().parents,'External file')
                b=(ROOT/k).read_bytes()
                manifest[k]=hashlib.sha256(b).hexdigest()
                z.writestr(k,b)
            z.writestr('REPAIRS21.json',json.dumps(dict(files=manifest,base=p['base'],parent=sha(PARENT),
                entry=str(R.relative_to(ROOT)/'README.md'),scope='Development overlay excluding raw sensor logs, model bundles and simulator.'),indent=2))
        with ZipFile(out) as z:z.extractall(tree)
        for k,h in manifest.items():need(sha(tree/k)==h,'Changed extraction')
        for md in (tree/R.relative_to(ROOT)).glob('*.md'):
            for link in re.findall(r'\]\(([^)]+)\)',md.read_text()):
                need((md.parent/link.split('#')[0]).exists(),'Missing '+link)
        for script in ('check_v21','check_feedback21','check_extension21','check_closure_evidence21','check_repairs21'):
            subprocess.run([sys.executable,'-B','handoff/'+script+'.py'],cwd=tree,env={'PYTHONDONTWRITEBYTECODE':'1'},check=True)
        with DEST.open('xb') as f:f.write(out.read_bytes())
        with DEST.with_suffix('.zip.sha256').open('x') as f:f.write(sha(DEST)+'  '+DEST.name+'\n')
        print('Verified',len(files),sha(DEST))
if __name__=='__main__':package()
