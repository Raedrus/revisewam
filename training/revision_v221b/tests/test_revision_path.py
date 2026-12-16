from dataclasses import replace
import pytest
import torch
from training.revision_v21.pools import Hand
from training.revision_v22 import planning,discovery
from training.revision_v221b import mechanism as case, revision_path as path, panel


def test_hand_archive_is_detached_and_never_imports_assessments():
    torch.manual_seed(228)
    hand=Hand(torch.rand(8,3,128,128),torch.rand(8,4,5),torch.randn(8,16,384))
    source=case.scenes(hand,'B_old_fit')
    old=discovery.learn(source,'OLD',None,steps=2,lr=.001,regularizer=.01,rank_weight=0.)
    for role in ('A_valid','A_access','B_old_fit','B_new_fit','B_new_valid'):
        with pytest.raises(ValueError):
            path.SealedHands.store(old,case.keys('forbidden',role,8,1),hand)
    data=case.keys('practice','A_fit',8,1)
    archive=path.SealedHands.store(old,data,hand)
    hand.image.zero_()
    archive.verify()
    assert archive.hands.image.any()
    archive.hands.finger.zero_()
    with pytest.raises(ValueError):archive.verify()


def test_matched_menu_excludes_later_measurements_and_different_resets():
    x=case.prefixes(7)
    menu=path.FutureMenu(x,torch.full((7,4),.25),torch.ones(7),torch.ones(7,dtype=torch.bool),
                 torch.zeros(1,3,128,192),torch.zeros(1,16,24,384),torch.zeros(7,64))
    for name in ['lift_summary','carry_summary','pickup_key','destination','localized_intent']:
        v=getattr(x,name).clone()
        v[0,0]+=1
        with pytest.raises(ValueError):replace(menu,prefix=replace(x,**{name:v}))
    with pytest.raises(ValueError):replace(menu,support=torch.ones(7))
    with pytest.raises(ValueError):replace(menu,survival=torch.full((7,),1.1))


def test_direct_control_cannot_use_imagined_transitions():
    torch.manual_seed(223)
    net=planning.OptionModel().eval()
    belief=torch.randn(1,64)
    options=planning.describe(panel.OPTIONS,10,10,'cpu')[None]
    x=net(belief,options,torch.zeros(1,7,64))
    y=net(belief,options,torch.randn(1,7,64))
    assert torch.equal(x['direct'],y['direct']) and not torch.equal(x['successor'],y['successor'])
    scores=tuple(x['direct'].detach()[0].sigmoid().tolist())
    assert panel.Forecast('a'*64,'b'*64,'c'*64,1,scores,(None,)*7).record()['goal'] is not None
