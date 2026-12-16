"""Independent legacy actor readback from observation packets, never part of control."""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from training.revision_v2.contracts import (ControlV2, check, digest, serial, publish, load, verify)
from training.revision_v2.isolation import assemble, isolated_broker
from training.revision_v2.sensors import images
from training.revision_v2.features import wrist_points
from training.revision_v2.actuator import dispatch, event
from training.revision_v2.feedback import lift_ok
from training.revision_v2.replay import camera
from .roles import ACTOR
from .contracts import REPORT, OUT, Observation22
from .isolation import isolated
from .journal import read, verify_choice


@contextmanager
def original():
    with TemporaryDirectory(prefix="reference22-") as tmp:
        d=Path(tmp)
        actor=isolated_broker(d)(assemble(d,ACTOR))
        try:
            yield actor
        finally:
            actor.close()


def reference(actor,o,first,px):
    crops=images(o.workspace,o.wrist)
    p=ControlV2(o.history,o.previous,crops[1],crops[0],o.tick,o.exposure,0,np.asarray(first['goal'],np.float32))
    action,logits,b,_=actor.predict(p,px)
    return np.r_[action.flatten(),logits.flatten(),b]


def preflight():
    from .probe import example
    from .isolation import POLICY
    from .contracts import hashes
    from .controller import bounded
    o=example()
    with original() as parent, isolated() as c:
        d=c.begin(o)
        verify_choice(o,d)
        raw=c.decode(digest(serial(d)))
        expected=reference(parent,o,d,wrist_points(o.wrist))
        check(np.array_equal(raw,expected), "Reimplementation does not match deployed actor")
        check(np.array_equal(bounded(o.history[-1],raw,0)[0],dispatch(o.history[-1],expected[:8])),
              "Motor substitution")
    return dict(model=c.identity,packet=o.key(),decision=digest(serial(d)),sensor_only=True,
                learned_actor_exact=bool(np.array_equal(raw,expected)),motor=digest(raw.tobytes()),
                isolated=hashes(POLICY))


def replay():
    folder=OUT/'wiring'
    authority=REPORT/'wiring-authority.json'
    verify(folder,load(folder/'seal.json'))
    result=load(folder/'outcome.json')
    check(result['authority']==digest(authority),"Wrong registration")
    rows=iter(read(folder/'journal.jsonl',result['authority'],result['head']))
    def take(kind,t):
        row=next(rows)
        check(row['kind']==kind and row['tick']==t, "Missing or extra event")
        return row['data']
    reset=take('entry',0)
    hist=np.array(reset['initial'],np.float32)
    prev=np.array(reset['rest'],np.float32)
    n=0
    choice=None
    clamps=0
    status='timeout'
    with isolated() as c, original() as parent:
        check(c.identity==reset['model']==load(authority)['model'], "Wrong actor bundle")
        for t in range(480):
            if t%3==0:
                rgb=[camera(folder/f'{t:04d}-{k}.png') for k in ('workspace','wrist')]
            o=Observation22(*rgb,hist,prev,t,t-t%3)
            decision=take('decision',t)
            verify_choice(o,decision,choice)
            check(c.begin(o)==decision,"Sensor-only replay changed choice")
            if t==0:
                choice=decision
                px=wrist_points(o.wrist)
                if choice['result']!='GRASP':
                    status=choice['result']
                    break
            details=take('proposal',t)
            raw=c.decode(digest(serial(decision)))
            check(raw.tolist()==details['raw'] and np.array_equal(raw,reference(parent,o,choice,px)),
                  'Actor command, hidden state or event disagreement')
            target=dispatch(hist[-1],raw[:8])
            clamps=clamps+1 if (np.max(abs(hist[-1,:7]+raw[:7]-target[:7]))>.010 or
                                abs(float(raw[7]-target[7]))>.005) else 0
            outcome=event(raw[64:67])
            veto='actor_abort' if outcome==2 else 'limit' if clamps>=5 else None
            check(details['veto']==veto and details['event']==outcome and details['severe']==clamps
                  and details['bounded']==target.tolist(),"Guard mismatch")
            if veto:
                status=veto
                break
            write=take('setter',t)
            resp=take('response',t)
            check(write['target']==target.tolist()==resp['readback'] and resp['substeps']==4,
                  'Applied target mismatch')
            n+=1
            hist=np.vstack((hist[1:],np.asarray(resp['q'],np.float32)))
            prev=target
            if outcome==1:
                status='lifted' if lift_ok(hist[-1]) else 'lift_failed'
                break
    check(next(rows,None) is None and n==result['writes'] and status==result['status'],
          "Outcome mismatch or unreported motion")
    verdict=dict(authority=digest(authority),seal=digest(folder/'seal.json'),first=choice,
                 commands=n,matched_original=n,matched_final_setter=n,matched_backend_readback=n,
                 exact=True,wiring_verified=n>0,physical_seating_tested=False,
                 sensor_lift=status=='lifted',status=status,final_gap_mm=float(hist[-1,7:].sum()*1000),
                 head=result['head'])
    publish(REPORT/'wiring-verification.json',verdict)
    print(verdict)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['probe']:
        print(preflight())
    else:
        check(sys.argv[1:]==['verify'],'Expected probe or verify')
        replay()
