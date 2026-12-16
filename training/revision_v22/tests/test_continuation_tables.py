import numpy as np
import pytest
from training.revision_v22 import continuation_tables as t


def test_motion_projection_is_absolute_before_averaging():
    s=t.states
    phase=np.array([s.PREFIX]+[s.WAIT]*2+[s.DWELL]+[s.WITHDRAW]*10)
    a=np.zeros((len(phase),8))
    a[:,1]=.01
    a[1:3,1]=[-.002,.002]
    a[-1,1]=1
    j=np.zeros((len(a),6,7))
    j[:,2,1]=1
    result=t.project(a,j,np.zeros_like(a),phase)
    assert result==dict(transfer=1,waiting=2.,withdrawal=10.)
    no=t.project(a,j,a,np.zeros_like(phase))
    assert all(v is None for v in no.values())
    assert t.fields(dict(request=0),result)['request_minus_transfer']==-1
    assert t.fields({},{})['request_minus_transfer'] is None
    a[3,0]=np.nan
    with pytest.raises(ValueError):t.project(a,j,a,phase)


def test_a_failed_gate_blocks_even_good_average_performance():
    rows=[]
    modes=('frozen','prompt_only','paired')
    for k in range(112):
        row=dict(parent=k//28,condition='delayed' if k%2 else 'prompt',slot=k,clear=True,present=True)
        for i,m in enumerate(modes):
            row[m]=dict(opening=2,wait_error=3.-i,withdraw_n=9,premature=False,requests=True,
                        finish=True,post=22,reclosed=0,withdraw=True)
        rows.append(row)
    reports={k:{arm:dict(passed=True) for arm in modes[1:]} for k in range(4)}
    assert t.f.metrics.summary(rows,reports)['passed']
    rows[0]['paired'].update(premature=True,finish=False)
    assert not t.f.metrics.summary(rows,reports)['passed']
    with pytest.raises(ValueError):t.f.metrics.summary(rows[1:],reports)
