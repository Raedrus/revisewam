import torch
from training.world_model.models_v2 import ActionDynamics
from training.revision_v2.fit import train_placement
from training.revision_v2.actors import SkillActor
from training.revision_v2.targets import weights_digest
from training.revision_v2.tests.test_pipeline import synthetic


def test_scorer_only_cannot_move_the_initializer_or_reader():
    _,b=synthetic(9,6)
    _,v=synthetic(6,8)
    actor=SkillActor(2)
    dyn=ActionDynamics(2)
    cfg=dict(lr=.001,weight_decay=.0001,outcome_updates=3,batch_episodes=4)
    parent,_=train_placement(actor,dyn,b,v,cfg,13)
    before=[weights_digest(m) for m in parent]
    child,_=train_placement(actor,dyn,b,v,cfg,20,control="score",parent=parent)
    assert before==[weights_digest(m) for m in parent]
    assert before[:2]==[weights_digest(m) for m in child[:2]]
    assert weights_digest(parent[2].head)!=weights_digest(child[2].head)
    for k,x in parent[2].state_dict().items():
        if not k.startswith(("head.","outcomes.")):
            assert torch.equal(x,child[2].state_dict()[k])


def test_paired_draw_direction():
    from training.revision_v2.choice_audit import pair_report,reversal
    panels=[dict(layout=layout,draw=i,indices=dict(core=a,constant=0),y=[a==0,a==1,False])
             for i in range(4) for a,layout in enumerate(("OI","IO"))]
    rev=reversal(panels)
    d=pair_report(panels)
    assert rev["reversals"]==[0,1,2,3]
    assert d["constant"]["gains"]==4 and not d["constant"]["losses"]
    assert d["constant"]["draw_gain"]==.5 and d["core"]["draw_gain"]==0.
