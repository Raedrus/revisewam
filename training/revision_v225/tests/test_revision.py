import torch,pytest
from training.revision_v225.revision import adjust,learn,Experience


def sample(action,c):
    return Experience(action,((.8,.2),)*3,(c,)*3)


def test_refinement_is_normalized_and_scoped():
    p=torch.tensor([[.4,.6],[.6,.4],[1.,0.]])
    h=torch.tensor([[2.,0.],[0.,0.],[0.,1.]])
    q=adjust(p,h)
    assert torch.equal(q[1:],p[1:])
    assert torch.allclose(q[0],torch.tensor([.6,.4]))
    assert torch.allclose(q.sum(1),torch.ones(3))
    assert torch.equal(p,adjust(p,h*0))


def test_scoped_feedback_and_contradictory_observations():
    fit=[sample(3,1)]*4+[sample(2,0),sample(2,0),sample(2,1)]+[sample(5,1)]
    result=learn(fit,[2]*3)
    assert result['active']==[False,False,False,True,False,False,False]
    assert all(y[3]==[0.,4.] and y[2]==[0.,0.] for y in result['counts'])
    with pytest.raises(ValueError):learn([dict(action=1,score=0)],[2]*3)
    with pytest.raises(ValueError):sample(1,2)
