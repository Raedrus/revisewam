import torch
from training.world_model.models_v2 import SkillRollout,STATE
from training.revision_v2.actors import SkillActor
from training.revision_v2.acquisition import ordering


def test_abort_is_absorbing():
    actor=SkillActor(1)
    count=0
    def decode(b,g,pinv):
        nonlocal count
        count+=1
        event=torch.zeros(len(b),8,3)
        event[0,:,2 if count==2 else 0]=1.
        event[1,:,1 if count==1 else 2]=1.
        return torch.ones(len(b),8,8)*.002,event
    actor.decode=decode
    m=SkillRollout(1,actor)
    r=m(torch.zeros(2,STATE),torch.zeros(2,3))
    assert r["mask"].tolist()==[[True,False,False],[True,False,False]]
    assert r["aborted"].tolist()==[True,False]
    assert (r["applied"][:,1:]==0).all()
    assert (r["states"][:,1:]==0).all()
    assert torch.equal(r["last"],r["states"][:,0])


def test_stop_if_no_candidate():
    summary=dict(attempts=28,draws=4,by_status={"withdrawn":28},visual_wins=7,
        lift=28,arrived=28,placed=28,contacts=[.97]*4)
    assert ordering(summary)[0]
    assert not ordering(summary|dict(visual_wins=5))[0]
    assert not ordering(summary|dict(contacts=[.97]*2))[0]
    assert not ordering(summary|dict(by_status={"timeout_withdrawal":6}))[0]
