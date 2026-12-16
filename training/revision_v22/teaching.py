"""Audit the actual teacher support for opening. No evaluation labels, scores or repairs."""
from collections import defaultdict
from training.revision_v2.contracts import OUT,load,check,digest
from training.revision_v2.registry import scheduled
from training.revision_v2 import corrections as prior
from training.revision_v21 import corrections,roles
from training.revision_v21.contracts import PARENT
import numpy as np
from .contracts import REPORT,ROOT,publish_once

REPORT_FILE=REPORT/'training-opening-support.json'


def study():
    table=defaultdict(lambda:dict(n=0,nonempty=0,opening=0))
    def add(goal,origin,requests):
        k=str(tuple(goal))+' '+origin
        t=table[k]
        t['n']+=1
        t['nonempty']+=bool(len(requests))
        t['opening']+=int((np.array(requests)>=.045).any())
    rows=scheduled()
    fit=load(PARENT/'fit.json')
    for r in rows:
        if r['role']=='demo_fit':
            f=OUT/'slots'/r['slot']
            check(load(f/'seal.json')['motion.npz']==digest(f/'motion.npz') and
                  digest(OUT/'imitation'/(r['slot']+'.json'))==fit['inputs'][r['slot']],'Unbound demo')
            with np.load(f/'motion.npz') as m:
                u=m['targets'][m['stage']==2]
                add(r['goal'],'demo_fit',u[:,7:].sum(1,dtype=np.float64))
        elif r['slot'] in fit['queries']:
            data=prior.read(r)
            add(r['goal'],'bc05_fit',data['proposed'][:,7:].sum(1,dtype=np.float64) if data else [])
    for r in roles.schedule('actor_rollin_fit'):
        x=corrections.read(r,False)
        add(r['goal'],'p1_fit',x['proposed'][x['mask'][:,0],7:].sum(1,dtype=np.float64) if x else [])
    totals={k:sum(v[k] for idx,v in table.items() if idx.startswith(('(22, 13)','(32, 13)','(32, 17)')))
            for k in ('n','nonempty','opening')}
    publish_once(REPORT_FILE,dict(table=dict(table),outer=totals,lineage=digest(REPORT/'motor-training-audit.json'),
                 file=digest(ROOT/'training/revision_v22/teaching.py'),training_only=True))
    print(totals)


if __name__=='__main__':study()
