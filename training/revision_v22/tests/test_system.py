import torch
from training.revision_v21.pools import Lineage, PickupPrefix
from training.revision_v21.fit_place import Evidence
from training.revision_v21.capability import Calibration
from training.world_model.models_v21 import Place21, ResponseExtension21
from training.revision_v22.planning import Ledger,OptionModel
from training.revision_v22.system import DecisionTrunk,ForecastRevision,ForecastInputs
from training.revision_v22.archive import seal_coarse,refine
from training.revision_v22.contracts import PANEL


def test_common_menu_full_rank_and_isolation():
    torch.manual_seed(221215)
    records=[Lineage(str(i),str(i//4),'A_fit',1,2,f'{i:064x}') for i in range(32)]
    c=torch.eye(4).repeat(8,1)
    code=torch.cat([c,torch.arange(32)[:,None].expand(32,4)//4],1)
    dictionary=refine(seal_coarse(records,c),records,code)
    forecast=ForecastRevision(dictionary.valid)
    reader=ResponseExtension21(Place21())
    model=DecisionTrunk(OptionModel(),reader,forecast).eval().requires_grad_(False)
    x=PickupPrefix(*(torch.randn(9,d) for d in (12288,6,3,4,64,64)))
    packet=ForecastInputs(x,torch.rand(9,4).softmax(-1),torch.ones(9,dtype=torch.bool))
    evidence=Evidence((100,70,50),(70,50,41))
    ledger=Ledger(40)
    options=ledger.offers(PANEL)
    limits={o:Calibration(10,12,1.,12,0) for o in options}
    state,summary=torch.randn(1,64),torch.randn(9,64)
    fixture=(torch.randn(1,4,32),torch.randn(1,32))
    def decide(flags):
        return model.compare(state,fixture,summary,ledger,PANEL,flags,limits,packet,dictionary,
                             evidence,fresh=True,maximum=40,refine=True)
    rec=decide([None]*9)
    assert rec['scores']==rec['prior'] and rec['index']==rec['incumbent']
    assert rec['scores'][-1] is None and rec['reasons'][-1]=='no_measured_handoff'
    assert decide(['unsupported']*9)['skill']=='ABSTAIN'
    # Perturb all task-only fields. The A forecast may not depend on any of them.
    a=model.forecast(packet)
    state.normal_()
    fixture[0].normal_()
    summary.normal_()
    decide([None]*9)
    assert all(torch.equal(u,v) for u,v in zip(a,model.forecast(packet),strict=True))


def test_coarse_world_precedes_extension_and_cold_place_needs_no_pickup():
    from training.revision_v22.archive import coarse_only
    import pytest
    torch.manual_seed(317)
    actors=[Lineage(str(i),str(i//4),'A_fit',1,2,f'{i:064x}') for i in range(32)]
    c=torch.eye(4).repeat(8,1)
    basis=coarse_only(seal_coarse(actors,c),actors,c)
    trunk=DecisionTrunk(OptionModel(),Place21(),ForecastRevision(basis.valid))
    trunk.eval().requires_grad_(False)
    px=PickupPrefix(*(torch.randn(9,n) for n in (12288,6,3,4,64,64)))
    prediction=ForecastInputs(px,torch.rand(9,4).softmax(-1),torch.zeros(9,dtype=torch.bool))
    fixture=trunk.fixture(torch.randn(1,3,128,192),torch.randn(1,16,24,384))
    ledger=Ledger(30)
    limits={o:Calibration(10,12,1.,12,0) for o in ledger.offers(PANEL)}
    proof=Evidence((100,65,50),(65,50,40))
    h=(torch.rand(1,3,128,128),torch.rand(1,4,5),torch.rand(1,16,384))
    def compare(refine=False):
        return trunk.compare(torch.randn(1,64),fixture,torch.randn(9,64),ledger,PANEL,
                [None]*9,limits,prediction,basis,proof,fresh=True,maximum=30,handoff=h,refine=refine)
    row=compare()
    assert row['skill']=='PLACE' and row['scores'][:-1]==[None]*8
    assert len(row['proposal']['skill'])==4 and len(row['r'][0][0])==1
    with pytest.raises(ValueError):
        compare(True)
