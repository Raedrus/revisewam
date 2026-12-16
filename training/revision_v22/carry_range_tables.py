"""Per-start M2 diagnostics, including all missed lifts and unresolved arrivals."""
import numpy as np
from . import carry_range as t,carry_range_forecast as fc
from .contracts import load,publish,check
from .completion_tables import encode

FILE=t.REPORT/'starts.csv'


def table():
    forecasts=load(fc.LOCK)['data']
    data={r['slot']:r for r in load(t.RESULT)['records']}
    rows=[]
    parents={}
    for assignment in load(t.SCHEDULE)['rows']:
        r=data[assignment['slot']]
        d=r['decision'] or {}
        arr=r['arrival'] or {}
        p=forecasts[r['slot']]
        group=parents.setdefault(r['group'],len(parents)+1)
        observed=arr.get('tab')
        extra=r['extra'] or [None,None]
        zero=p.get('zero',[None,None])
        prediction=p.get('prediction',[None,None])
        rows.append(dict(parent=group,rack=r['layout'],grasp_x_mm=r['goal'][0],grasp_z_mm=r['goal'][1],
             intervention=r['arm'],status=r['status'],lift_ok=r['lift_ok'],carry_writes=r['carry'],
             calls=r['calls'],writes=r['written'],clamped=r['clamps'],base_dx_mm=r.get('base'),
             request_dx_mm=extra[0],request_pitch_deg=extra[1],total_dx_mm=r.get('total'),
             old_support=p.get('reason','extrapolation' if p.get('extrapolation') else 'inside'),
             zero_x_mm=zero[0],zero_pitch_deg=zero[1],forecast_x_mm=prediction[0],forecast_pitch_deg=prediction[1],
             observed_x_mm=observed[0]-340. if observed else None,observed_pitch_deg=observed[1] if observed else None,
             estimated_slip_mm=r.get('slip_mm'),distance_mm=d.get('distance'),admitted=d.get('admit'),
             reason=d.get('reason',r['status']),slot=r['slot'],seal=r['seal']))
    check(len(rows)==len(forecasts)==len(data)==96 and len(parents)==6,'Missing charge')
    return encode(list(rows[0]),rows)


if __name__=='__main__':publish(FILE,table())
