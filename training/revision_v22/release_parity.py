"""Replay the legacy and isolated P1 decoders on identical training entries without motion."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import shutil
from training.revision_v2.replay import unpack
from training.revision_v21.instrument import packets
from training.revision_v21.route_actor import RoutedActor
from training.revision_v21.journal import consumed
from training.revision_v21.invocation import START
from training.revision_v21.contracts import OUT as ORIGINAL
from . import demo_support as demos,release_client as client,clearance_demo as new
from .contracts import load,digest,check,publish,hashes,HERE,REPORT


def run():
    check(load(demos.RESULT)['role']=='demo_fit','Invalid parity source')
    requests=[]
    for r in demos.jobs():
        f=demos.BASE/'slots'/r['slot']
        check(r['role']=='demo_fit' and consumed(f,r,digest(demos.AUTH)),'Not teacher data')
        info=load(f/'outcome.json')
        if info['status']!='withdrawn':continue
        rec=packets(f,unpack(f/'motion.npz'),info,load(f/'command.json'),unpack(f/'images.npz')['crops'])
        p,pixel,_=next(row for row in rec if row[0].stage==2)
        z=load(f/'admission.json')['measurement']['parameters'][:6]
        requests.append((p,pixel,z,digest(f/'seal.json')))
    check(len(requests)==32,'Unexpected parity population')
    with TemporaryDirectory(prefix='p1-prior-') as root:
        original=RoutedActor(Path(root))
        try:before=[original.predict(p,x,START)[0] for p,x,z,_ in requests]
        finally:original.close()
    src=ORIGINAL/'actors'
    manifest={k:v for k,v in load(src/'bundle.json').items() if k.startswith('P1-')}
    with TemporaryDirectory(prefix='p1-worker-') as root:
        prior=Path(root)/'prior'
        runtime=Path(root)/'isolated'
        runtime.mkdir()
        for k in manifest:
            (prior/k).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src/k,prior/k)
        publish(prior/'bundle.json',manifest)
        actor=client.ReleaseClient(runtime,prior,manifest,None)
        try:
            for i,(p,x,z,_) in enumerate(requests):
                actor.features=z
                out,_=actor.predict(p,x,START)
                check(np.array_equal(out,before[i]),'Changed P1 output')
        finally:actor.close()
    publish(new.DESTINATION/'decoder-parity.json',dict(n=len(requests),seals=[r[-1] for r in requests],
            role='demo_fit',motion=False,weights=manifest,old=original.identity,new=actor.identity,
            sources=hashes([*client.runtime_files(),HERE/'release_client.py',HERE/'release_parity.py',
                    demos.AUTH,demos.RESULT,REPORT/'motor-training-audit.json'])))
    print('Exact P1 entries',len(requests))


if __name__=='__main__':run()
