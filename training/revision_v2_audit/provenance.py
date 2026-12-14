"""Independent rerun of the sensor-to-command chain for every choice and video."""
from pathlib import Path
import numpy as np
from training.revision_v2.contracts import ROOT, OUT, REPORT, digest, check, load, serial, SKILLS
from training.revision_v2.registry import scheduled
from training.revision_v2.cohorts import locked
from training.revision_v2.isolation import replay
from training.revision_v2.replay import unpack
from training.revision_v2.dataset import RECORD
from training.revision_v2.actuator import dispatch,event
from training.revision_v2.sensors import pickup_frame
from training.revision_v2.start_audit import start_only

DEST=ROOT/"reports/revision-v2-diagnosis-20261214"


def inspect(row):
    f=OUT/'slots'/row['slot']
    info=load(f/'outcome.json')
    cmd=load(f/'command.json')
    data=unpack(f/'motion.npz')
    raw=np.fromfile(f/'policy.bin',dtype=RECORD)['values']
    obs=start_only(f)
    xy,axis=pickup_frame(obs.workspace,obs.wrist,obs.measured[-1])
    check(np.array_equal(xy,cmd['local']['tab_xyz']) and np.array_equal(axis,cmd['local']['tab_axis']),"Start")
    check(info["source"]=="actor" and info["assistance"]==0,"Assistance")
    stages=[]
    for j in range(3):
        i=np.where(data['stage']==j)[0]
        if len(i)==0:
            continue
        t=data["targets"][i]
        q=data["q"][i]
        raw_delta=raw[i,:8]
        # Independent reassembly, compare the post-clamp targets and the measured movement separately.
        re=np.stack([dispatch(qi,ai) for qi,ai in zip(q,raw_delta)])
        check(np.array_equal(t,re),"Dispatch mismatch")
        ev=[event(z) for z in raw[i,64:67]]
        check(not any(ev[:-1]) and ev[-1]!=2,"Continuation")
        proposed=q[:,:7]+raw_delta[:,:7]
        poses=data['q'][i[0]:i[-1]+2,:7]
        motion=np.diff(poses,axis=0)
        stages.append(dict(stage=SKILLS[j],n=len(i),finish=ev[-1]==1,
            clipped_arm=int((abs(proposed-t[:,:7]).max(1)>1e-6).sum()),
            clipped_jaw=int((abs(t[:,7]-raw_delta[:,7])>1e-6).sum()),
            arm_distinct=len(np.unique(t[:,:7],axis=0)),
            mean_measured_step_mrad=float(np.abs(motion).mean()*1000),
            mean_target_change_mrad=float(np.abs(np.diff(t[:,:7],axis=0)).mean()*1000),
            issued_measured_mae_mrad=float(abs(t[:,:7]-poses[1:]).mean()*1000)))
    return dict(slot=row['slot'],stages=stages,holds=int((data['stage']==3).sum()),
        undispatched=len(raw)-int((data["stage"]!=3).sum()),result=info["status"])


def main():
    choices=locked('k0_choice')['rows']
    rows={r['slot']:r for r in scheduled()+choices}
    vids={}
    for f in sorted(REPORT.glob("*.mp4")):
        e=load(f.with_suffix(".json"))
        check(e['sha256']==digest(f),'video')
        v=e.get('alternatives',[e])
        for item in v:
            folder=OUT/"slots"/item['slot']
            check(item['executed']==digest(folder/'issued.bin') and item['seal']==digest(folder/'seal.json'),
                  'provenance')
        vids[f.name]=[r['slot'] for r in v]
    shown=set(sum(vids.values(),[]))
    selected=choices+[r for s,r in rows.items() if s in shown and r not in choices]
    print("Separate sensor-only package replay",len(selected),len(shown),flush=True)
    result=replay(OUT/"actors/bc05",selected)
    records={x["slot"]:x for x in result['records']}
    check(len(records)==len(selected),"Repeated replay")
    out=dict(videos=vids,replay=result,all_commands=sum(x['ticks'] for x in records.values()),
             video_commands=sum(records[k]['ticks'] for k in shown),
             choices=sum(records[r['slot']]['ticks'] for r in choices),
             records=[inspect(r) for r in selected])
    print(out['all_commands'],out['video_commands'],out['choices'])
    (DEST/"motor.json").write_bytes(serial(out))


if __name__=="__main__":
    main()
