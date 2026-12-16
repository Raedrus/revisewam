"""Independent, abstaining multi-view handoff. No setup, policy or outcome inputs."""
from collections import defaultdict
import numpy as np
from training.revision_v2.contracts import check
from training.revision_v21.foreground import crop_pair
from training.revision_v21.handoff import gate,location
from training.revision_v21_repair.contour import estimate

VISIBLE=('clear','housing')


def candidate(wrist,workspace,h):
    _,parts,_=crop_pair(wrist,workspace,h)
    result=estimate(wrist,workspace,h)
    result['visibility']=parts[0].state
    return result


def calibration(rows):
    errors=defaultdict(dict)
    for row in rows:
        check(row['role']=='hand_cal','No calibration from assessment')
        prediction,reference=row['candidate'],row['reference']
        if 'center' not in prediction or 'centre_mm' not in reference:
            continue
        delta=np.linalg.norm(np.subtract(prediction['center'],reference['centre_mm']))
        check(np.isfinite(delta),'Invalid residual')
        group=row['parent']
        table=errors[prediction['visibility']]
        table[group]=max(float(delta),table.get(group,0.))
    data={}
    for label in VISIBLE:
        values=list(errors[label].values())
        r=float(np.quantile(values,.90,method='higher'))+.5 if len(values)>=4 else None
        data[label]=dict(parents=errors[label],radius=r,eligible=r is not None and r<=3.)
    return data


def assess(prediction,h,cal):
    vis=prediction['visibility']
    if 'center' not in prediction or vis not in VISIBLE or not cal[vis]['eligible']:
        return dict(admit=None,reason='unresolved_or_uncalibrated')
    r=cal[vis]['radius']
    check(np.isfinite(r) and 0<=r<=3.,'Unqualified radius')
    p=np.asarray(prediction['parameters'])
    check(p.shape==(8,) and np.isfinite(p).all() and np.array_equal(p[:3],prediction['center']),
          'Pose mismatch')
    distance=location(h[-1],p[:3])
    if np.max(abs(p[3:6]))>=24.8 or not gate(h[-1],0.):
        return dict(admit=False,reason='pose_or_possession',distance=distance)
    if distance+r<=10.:
        return dict(admit=True,reason='covered',distance=distance)
    if distance-r>10.:
        return dict(admit=False,reason='outside',distance=distance)
    return dict(admit=None,reason='boundary',distance=distance)
