import torch
from training.revision_v22 import jaw_coordination as j
from training.revision_v22.release_actor import ReleaseActor
from training.revision_v22.lip_launch import missing


def test_penalty_only_on_predeclared_focus():
    assert not missing(j)
    value=torch.tensor([[[-8.,0.,8.],[4.,4.,4.],[7.,1.,2.]]])
    target=torch.tensor([[.002,.04,.002]])
    mask=torch.tensor([[True,True,False]])
    weight=mask.float()/2
    focus=j.boundary(target,mask,value)
    assert not focus[0,2] and focus.sum()==1.
    base=j.objective(target,weight,focus,value,False)
    joint=j.objective(target,weight,focus,value,True)
    assert joint>base
    value[0,2]=1000.
    assert j.objective(target,weight,focus,value,True)==joint


def test_only_issued_jaw_parameters_move():
    model=ReleaseActor().eval().requires_grad_(False)
    before=j.readout([model]*3)
    new=j.export_state(model,before[0]+1.)
    assert torch.equal(new['motor.weight'][8:],model.motor.weight[8:])
    assert torch.equal(new['motor.weight'][:7],model.motor.weight[:7])
    assert not torch.equal(new['motor.weight'][7],model.motor.weight[7])
    assert torch.equal(new['event.weight'],model.event.weight)
    assert torch.equal(new['memory.weight_ih_l0'],model.memory.weight_ih_l0)


def test_no_qualification_by_suppressing_release():
    parent=dict(partial=15,split=20,requests=46)
    better=dict(partial=3,split=9,requests=46)
    demo=dict(n=48,requests=48,post_reclose=0,label_errors=2,labels=10549)
    assert j.screen(parent,better,demo)
    assert not j.screen(parent,dict(better,requests=35),demo)
    assert not j.screen(parent,better,dict(demo,post_reclose=1))
