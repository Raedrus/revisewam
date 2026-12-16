"""Synthetic integration exercise. No simulation, user episodes, task credit or exported weights."""
from dataclasses import replace,fields
import sys
import torch
import numpy as np
from training.revision_v21.pools import Lineage,Hand,Placement,PickupPrefix
from training.revision_v22 import discovery,forecast,archive,placement
from training.revision_v22.events import Scope,Invocation,reduce_events
from training.revision_v22.contracts import PANEL,digest,check,serial,load,publish,hashes,verify,ROOT
from . import revision_path as path
from .world_data import REPORT,HERE

RESULT=REPORT/'synthetic-integration.json'
SEED=22151


def keys(name,role,n,width):
    return tuple(Lineage(f'{name}/{i}',f'{name}/{i//width}',role,1,10,digest(serial(['synthetic',name,i])))
                 for i in range(n))


def event(kind):
    q=np.zeros((49,9),np.float32)
    q[:2,7:]=.01
    q[2:,7:]=.03
    if kind=='closed':q[:,7:]=.01
    if kind=='reclosed':q[-1,7:]=.01
    u=q[1:].copy()
    u[3:]=u[2]
    return reduce_events(Scope(('PLACE',),True),[Invocation('PLACE',0,3,'finish',True)],q,u,
                         'withdrawn',kind if kind in ('s','m') else 'u')


def select_sensors(hand,ids):
    return Hand(*(x[ids].clone() for x in hand.triple()))


def scenes(hand,role):
    # Artificial fixtures with both classes at each event. All labels are unit-test constants.
    ids=torch.arange(16)%8
    code=torch.arange(16)//8
    calls=['s','m','closed','reclosed','s','m','s','m']
    if role!='B_old_fit':calls=['s','m','closed','reclosed','m','s','m','s']
    labels=tuple(event(calls[(i+int(code[i])*4)%8]) for i in range(16))
    local=torch.zeros(16,3,128,192)
    local[:,:,:,70:95]=1
    context=torch.zeros(16,16,24,384)
    context[:,:,:,0]=1
    for i,c in enumerate(code.tolist()):
        local[i,c,30:90,15:50]=1
        context[i,:,3:7,c+1]=1
    packet=Placement(select_sensors(hand,ids),local,context,torch.zeros(16,64))
    return discovery.Batch(keys(role,role,16,2),labels,tuple(range(16)),packet)


def prefixes(n):
    k=len(PANEL)
    check(n%k==0,'Incomplete synthetic menus')
    action=torch.tensor(np.stack([u.normalized() for u in PANEL])).repeat(n//k,1)
    scene=torch.arange(n)//k%2
    rgb=torch.zeros(n,12288)
    rgb[:,::2]=scene[:,None].float()
    rgb[:,1::2]=1.-scene[:,None].float()
    return PickupPrefix(rgb,torch.cat((torch.zeros(n,4),action),1),torch.zeros(n,3),
                  torch.zeros(n,4),torch.zeros(n,64),torch.zeros(n,64))


def inputs(n,hand):
    # Repeated sensor motifs allow independent parents to cover each dictionary cell.
    ids=(torch.arange(n)%len(PANEL)+(torch.arange(n)//len(PANEL)%2)*4)%8
    return select_sensors(hand,ids)


def coarse_model(basis,practice,x):
    # Reset code uses a learned command-conditional frequency with unit pseudocounts.
    cell=torch.cdist(practice.old/basis.scale,basis.original/basis.scale).argmin(-1)
    labels=x.command()
    matrix=[]
    for j in range(len(PANEL)):
        rows=(labels==labels[j]).all(1)
        hist=torch.bincount(cell[rows],minlength=4).float()+1
        matrix.append(hist/hist.sum())
    return torch.stack(matrix)


def exercise():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    hand=Hand(torch.rand(8,3,128,128),torch.rand(8,4,5),torch.randn(8,16,384))
    old=scenes(hand,'B_old_fit')
    cfg=dict(steps=4,lr=.002,regularizer=.01,rank_weight=0.)
    core=discovery.learn(old,'OLD',None,**cfg)
    book=path.SealedHands.store(core,keys('dictionary','A_fit',32,8),
                                select_sensors(hand,torch.arange(32)%8))
    practice=path.SealedHands.store(core,keys('practice','A_fit',56,7),inputs(56,hand))
    basis=archive.seal_coarse(book.records,book.old)
    x=prefixes(56)
    frozen=(book.key(),practice.key(),core.seal)
    before=coarse_model(basis,practice,x)
    new=scenes(hand,'B_new_fit')
    arms={}
    for key in ('SCORE','FIXTURE','WIDTH','EXTEND'):
        torch.manual_seed(SEED+1)
        arms[key]=discovery.learn(new,key,core,**cfg)
    held=scenes(hand,'B_new_valid')
    pred={k:discovery.predictions(a,held) for k,a in dict(arms,OLD=core).items()}
    b_gains={k:discovery.compare(held,v,pred['EXTEND'])['joint']['gain']['estimate']
             for k,v in pred.items() if k!='EXTEND'}
    updated,trail=path.fit_revisions(core,arms['EXTEND'],book,practice,x,steps=12,lr=.002,folds=4)
    check(frozen==(book.key(),practice.key(),core.seal) and basis.seal==trail['dictionary'],'Old state drift')
    records=keys('challenge','A_access',28,7)
    support=torch.ones(28,dtype=torch.bool)
    support[6::7]=False
    query=prefixes(28)
    locked={}
    menus=[]
    for k,u in updated.items():
        locked[k]=u.fit.predict(records,query,before.repeat(4,1),support,11)
    for i in range(4):
        ids=list(range(i*7,i*7+7))
        prefix=forecast.subset(query,ids)
        j=(i//2)*8
        example=path.FutureMenu(prefix,before,torch.ones(7),support[ids],
                     held.packet.local[j:j+1],held.packet.context[j:j+1],torch.zeros(7,64))
        for k,v in updated.items():
            alternatives=path.rank(arms['EXTEND'],v,example)
            check(alternatives['choice']!=6 and alternatives['incumbent']!=6,'Unsupported action')
            delta=np.subtract(alternatives['after'],alternatives['before'])
            check(np.max(abs(delta-np.add(alternatives['coarse'],alternatives['within'])))<1.e-10,'Decomposition')
            menus.append(dict(group=i,variant=k,**alternatives))
        refused=path.rank(arms['EXTEND'],updated['scene'],replace(example,support=torch.zeros(7,dtype=torch.bool)))
        check(refused['choice'] is None,'No-support behavior')
    # Only after all forecast locks and rankings exist, reveal the matching synthetic hands.
    reveal=arms['EXTEND'].export()(inputs(28,hand))
    assess={name:u.fit.assess(locked[name],records,reveal,12) for name,u in updated.items()}
    check(len(trail['book']['records'])+len(trail['fit']['records'])==88,'Lost old hand')
    return dict(case='Artificial sensor tensors and event fixtures. Software integration only.',
          initial=core.seal,reader=trail['export'],seed=SEED,archive_seals=list(frozen[:2]),
          decisions=menus,relabels=88,dictionary_hands=32,forecast_hands=56,additional_pickups=0,
          support=updated['scene'].fit.dictionary.valid.tolist(),b_gains=b_gains,
          accesses={k:dict(assigned=v['assigned'],evaluated=v['evaluated'],
                  lock=v['lock'],conditional=v['conditional']['estimate']) for k,v in assess.items()},
          live=False,model_promotion=False,transfer_claim=False,task_credit=False,external=False)


if __name__=='__main__':
    value=exercise()
    if sys.argv[1:]==['record']:publish(RESULT,value)
    elif sys.argv[1:]==['verify']:check(serial(value)==serial(load(RESULT)),'Software exercise changed')
    else:raise ValueError('Unknown operation')
    print('SYNTHETIC ONLY',value['relabels'],len(value['decisions']))
