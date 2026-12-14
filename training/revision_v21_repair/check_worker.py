"""Closed practice replay on identical inputs. Guard/dispatch remains outside the worker."""
from contextlib import ExitStack
from unittest.mock import patch
import time,cv2,torch,numpy as np
from training.revision_v2.contracts import check,load,digest,publish
from training.revision_v21 import instrument,executor,opening,carry_fit
from training.revision_v2.replay import camera
from .common import R,AUTH,SCHEDULE,PRACTICE,parents,validated,D
from .fit import MODEL,RESULT,RULE
from .execute import local_actor
from .kernel import residual

def run():
    validated(AUTH)
    validated(RULE)
    fit=load(RESULT)
    check(fit['model']==digest(MODEL),'Wrong model')
    ctx=dict(parents(),model=digest(MODEL))
    table={r['slot']:r for r in load(SCHEDULE)['rows']}
    ids=[x['slot'] for x in fit['rows'] if x['request']]
    check(ids,'No complete practice prefix')
    counts=[0,0,0]
    changed=0
    records=[]
    with ExitStack() as stack,patch.object(instrument,'OUT',PRACTICE):
        new=local_actor(stack,ctx)
        for slot in ids[:3]:
            f=PRACTICE/'slots'/slot
            m,info,cmd,crops=instrument.read(table[slot],digest(AUTH))
            old=np.fromfile(f/'motor.bin',dtype=executor.LOG)
            x=carry_fit.design(camera(f/'lift-wrist.png'))
            offset=residual(load(MODEL),x[1:])
            diff=[]
            for j,(p,px,applied) in enumerate(instrument.packets(f,m,info,cmd,crops)):
                raw,key=new.predict(p,px,'P1')
                check(old[j]['sha'].tobytes().hex()==key,'Input mismatch')
                before=old[j]['raw']
                if p.stage!=1:
                    check(np.array_equal(raw,before),'GRASP or PLACE changed')
                else:
                    dx=float(raw[150]-before[150])*80.
                    check(abs(dx-offset)<1.e-4 and raw[151]==before[151],'Endpoint mismatch')
                    check(np.array_equal(raw[88:150],before[88:150]),'Unrequested hidden-state change')
                    diff.append(dx)
                    changed+=int(not np.array_equal(raw[:8],before[:8]))
                counts[p.stage]+=1
            check(len(old)==j+1 and len(diff)>0,'Incomplete replay')
            records.append(dict(slot=slot,seal=digest(f/'seal.json'),offset=offset,observed=diff[0]))
    check(min(counts)>0 and changed>0,'No behavior contrast')
    publish(R/'worker-check.json',dict(passed=True,counts=counts,changed=changed,rows=records,
            worker=new.key,model=digest(MODEL),fit=digest(RESULT),checked_ns=time.time_ns(),
            code={k:digest(D/k) for k in ('check_worker.py','execute.py','local_worker.py','kernel.py')}))
    print('Replayed',counts,'changed CARRY',changed)

if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run()
