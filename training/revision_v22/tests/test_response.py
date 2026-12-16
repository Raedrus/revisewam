import torch
import numpy as np
from training.revision_v2.actors import SkillActor
from training.revision_v2.features import wrist_points
from training.revision_v22.identified import optical_features,goal_request,regress


def test_deployed_sensor_order():
    torch.manual_seed(11)
    m=SkillActor(1)
    m.endpoint.normal_(std=.01)
    for y in (218,360,420):
        w=np.zeros((960,1280,3),np.uint8)
        w[y:y+180,540:661]=[245,144,35]
        prior,_=optical_features(w,{'parameters':[0]*8},m.endpoint[:,0].tolist())
        true=m.context(torch.from_numpy(wrist_points(w))[None],torch.zeros(1,6),
                       torch.zeros(1,3))[0,6]
        assert abs(1000*float(true)-prior[0])<.001


def test_identification_and_trust_region():
    rng=np.random.default_rng(70)
    u=np.array([[0.,0.],[2,0],[-2,0],[0,4],[0,-4]]*9)
    x=rng.normal(size=(len(u),4))
    y=u@np.array([[.9,.14],[.1,.5]])
    B,err=regress(x,y*0.,u,y,np.arange(len(u))//5)
    assert err<1e-10 and np.allclose(B[-2:],[[.9,.14],[.1,.5]],atol=.002)
    for v in rng.normal(size=(50,2))*8:
        assert np.abs(goal_request(B,v,'both')/[2,4]).sum()<=1+1e-12
        assert goal_request(B,v,'x')[1]==0
