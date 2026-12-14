"""Recheck branch assignments against the last raw PLACE proposals and encoder traces."""
from collections import Counter
import numpy as np
from training.revision_v2.contracts import OUT,load,check,digest,serial
from training.revision_v2.dataset import RECORD
from training.revision_v2.replay import unpack
from training.revision_v2.actuator import dispatch,event
from .provenance import DEST


def diagnose(s):
    f=OUT/'slots'/s['slot']
    seal=load(f/'seal.json')
    for n in ('motion.npz','policy.bin'):
        check(digest(f/n)==seal[n],"Command history")
    m=unpack(f/'motion.npz')
    r=np.fromfile(f/'policy.bin',dtype=RECORD)['values']
    n=int((m['stage']!=3).sum())
    px=np.flatnonzero(m['stage']==2)
    check(n==len(r)-int(s['status'].startswith('abort_')),"Dispatch length")
    out=dict(slot=s["slot"],role=s["role"],opening=s["opening"],later=s["later"],
             status=s["status"],visual=s["visual"])
    if len(px):
        raw=m['targets'][px,7:].sum(1)
        moved=m['q'][px+1,7:].sum(1)
        out.update(request_max_mm=float(raw.max()*1000),response_max_mm=float(moved.max()*1000),
            final_request_mm=float(raw[-1]*1000),final_response_mm=float(m["q"][-1,7:].sum()*1000),
            issued=int((raw>=.045).sum()),responded=int((moved>=.045).sum()),
            reclosed=bool(s["opening"] and s["status"]=="withdrawn" and m["q"][-1,7:].sum()<.045))
    if s["status"]=="abort_limit_withdrawal":
        raw=r[-5:,:8]
        q=m['q'][n-4:n+1]
        applied=np.stack([dispatch(a,b) for a,b in zip(q,raw,strict=True)])
        check(np.array_equal(applied[:-1],m['targets'][n-4:n]) and all(event(z)!=2 for z in r[-5:,64:67]),"Guard history")
        arm=np.max(np.abs((q[:,:7]+raw[:,:7])-applied[:,:7]),axis=1)
        jaw=np.abs(raw[:,7]-applied[:,7])
        check(np.all((arm>.010)|(jaw>.005)),"Guard mismatch")
        out.update(guard_jaw_only=bool((jaw>.005).all() and (arm<=.010).all()),
            guard_raw_per_jaw_mm=(raw[:,7]*1000).tolist(),guard_arm_error_mrad=(arm*1000).tolist())
    return out


def main():
    rows=load(DEST/'sensor.json')['rows']
    out=[diagnose(r) for r in rows if r['role'] in ('actor_valid-05','actor_valid-06',
        'actor_qualify','judge_transfer','B_old_fit','B_old_valid','select')]
    print(Counter((r['role'],r['guard_jaw_only']) for r in out if "guard_jaw_only" in r))
    print(Counter((r['role'],r['reclosed']) for r in out if r.get("opening") and r['status']=='withdrawn'))
    (DEST/'causes.json').write_bytes(serial(out))


if __name__=="__main__":
    main()

