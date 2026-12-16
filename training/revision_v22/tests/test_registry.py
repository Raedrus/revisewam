from dataclasses import replace
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest
from training.revision_v22.registry import Registry,Allocation,Source,envelope,digest,serial


def key(i):
    return digest(str(i).encode())


def enroll(signer,allocations,prior=(),t=100):
    prev=prior[-1].head if prior else '0'*64
    msg=envelope('allocation',key('plan'),prev,t,allocations)
    return Registry(signer.public_key().public_bytes_raw(),key('plan'),prev,t,allocations,signer.sign(msg),prior=prior)


def add(reg,signer,row,t):
    signature=signer.sign(envelope('source',reg.plan,reg.head,t,(row,)))
    reg.ingest(row,t,signature)


a=Allocation(key('1'),key(2),'A_fit','pickup','1',key(3),key(4))
b=Allocation(key('5'),key(6),'A_access','pickup','1',key(3),key(7))
x=Source(a.slot,'complete',101,107,key(8),(key(9),),(0,))
y=Source(b.slot,'abort',111,116,key(10),(key(11),),(1023,))


def test_roles_and_future_and_replay_denied():
    signer=Ed25519PrivateKey.generate()
    reg=enroll(signer,(a,b))
    with pytest.raises(ValueError):
        add(reg,Ed25519PrivateKey.generate(),x,110)
    with pytest.raises(ValueError):
        add(reg,signer,x,106)
    add(reg,signer,x,110)
    with pytest.raises(ValueError):
        reg.freeze(reg.head)
    with pytest.raises(ValueError):
        add(reg,signer,x,120)
    with pytest.raises(ValueError):
        add(reg,signer,replace(y,views=x.views),120)
    add(reg,signer,y,120)
    reg.freeze(reg.head)
    def request(role='A_fit',use='fit',lane='pickup',slots=(a.slot,)):
        return reg.authorize(role,use,lane,slots,cycle='1',expected=reg.head)
    assert request()==(x,)
    with pytest.raises(ValueError):
        request('A_access',slots=(b.slot,))
    with pytest.raises(ValueError):
        request(slots=(a.slot,b.slot))
    with pytest.raises(ValueError):
        request(lane='placement')
    with pytest.raises(ValueError):
        enroll(signer,(replace(b,slot=key(12)),),(reg,),200)
    with pytest.raises(TypeError):
        reg.sources[a.slot]=y


def test_siblings_and_similar_images():
    signer=Ed25519PrivateKey.generate()
    with pytest.raises(ValueError):
        enroll(signer,(a,replace(b,parent=a.parent)))
    reg=enroll(signer,(a,b))
    add(reg,signer,x,110)
    add(reg,signer,replace(y,sketches=(3,)),120)
    with pytest.raises(ValueError):
        reg.freeze(reg.head)
    msg=serial(dict(schema='rw22-v1',kind='distinct',plan=reg.plan,parent=reg.head,
                    issued=121,pairs=sorted(reg.review)))
    with pytest.raises(ValueError):
        reg.clear_distinct(121,signer.sign(b'another pair'))
    reg.clear_distinct(121,signer.sign(msg))
    reg.freeze(reg.head)


def test_charged_interruption_cannot_disappear():
    signer=Ed25519PrivateKey.generate()
    reg=enroll(signer,(a,replace(b,role='A_fit')))
    add(reg,signer,x,110)
    add(reg,signer,replace(y,state='interrupted',sketches=(),views=()),120)
    reg.freeze(reg.head)
    with pytest.raises(ValueError):
        reg.authorize('A_fit','fit','pickup',[a.slot],cycle='1',expected=reg.head)
    out=reg.authorize('A_fit','fit','pickup',[a.slot,b.slot],cycle='1',expected=reg.head)
    assert out[1].state=='interrupted'
