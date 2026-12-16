import torch,pytest
from training.revision_v225b import kernel as k


def test_posterior_respects_actions_and_missing_support():
    action=torch.arange(7).repeat(4)
    w=k.conditional(torch.zeros(7,28),action)
    assert torch.equal(w,torch.eye(7).repeat(1,4)/4)
    with pytest.raises(ValueError):k.conditional(torch.zeros(7,6),action[:6])


def test_joint_kernel_can_invert_without_layout_id():
    common=dict(fixture=torch.tensor([[1.],[1.],[0.],[0.]]),scale=torch.tensor(.5),
                outcome=torch.tensor([1.,0.,0.,1.]))
    d=torch.tensor([[0.,2.,0.,2.],[2.,0.,2.,0.]])
    results=[k.evaluate(torch.tensor([[v]]),common,d,d) for v in (1.,0.)]
    assert results[0][0]>.95 and results[0][1]<.05 and results[1][1]>.95 and results[1][0]<.05
    assert torch.allclose(k.evaluate(torch.ones(1,1),common,d.flip(0),d.flip(0)),results[0].flip(0))


def test_query_is_sensor_only():
    with pytest.raises(ValueError):k.arrival_distribution(dict(candidate=1,truth=True),0,{})
