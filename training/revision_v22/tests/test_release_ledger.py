import numpy as np
import pytest
from training.revision_v22 import release_ledger as ledger,signed_demo as demo
from training.revision_v22.lip_launch import missing


def test_signed_demo_inputs():
    assert not missing(demo) and not missing(ledger)
    cfg=demo.load(demo.PLAN)
    rows=demo.assign(cfg,'level')
    assert len({r['slot'] for r in rows})==56
    assert set(r['role'] for r in rows)=={'demo_fit'}
    assert len({r['group'] for r in rows})==4
    with pytest.raises(ValueError):demo.assign(cfg,None)


def test_ingest_sign_declare_distinct_and_reject_tampering(tmp_path,monkeypatch):
    for name,path in [('OUT','out'),('REPORT','report'),('KEY','k')]:
        monkeypatch.setattr(ledger,name,tmp_path/path)
    monkeypatch.setattr(ledger,'sketch',lambda _:0)
    cfg=demo.load(demo.PLAN)
    population=demo.assign(cfg,'yaw')
    rows=population[::14]
    ledger.allocate('test',demo.PLAN,rows,'a'*64)
    root=tmp_path/'raw'
    for j,row in enumerate(rows):
        writer=ledger.Recorder('test',demo.PLAN,rows,'a'*64,root)
        f=root/row['slot']
        demo.claim(f,row,'b'*64)
        demo.publish(f/'command.json',dict(local=dict(tab_xyz=[.25+j*.001,.05,0],tab_axis=[1.,0.])))
        demo.publish(f/'start-workspace.png',str(j).encode())
        demo.publish(f/'seal.json',{p.name:demo.digest(p) for p in f.iterdir()})
        writer.capture(f.name,'withdrawn')
    writer.finish()
    book=ledger.authorize('test')
    assert len(book.sources)==4 and book.locked
    with pytest.raises(ValueError):ledger.authorize('test',use='screen')
    result=ledger.load(ledger.locked('test'))
    result['records'][0]['source']['payload']='f'*64
    ledger.locked('test').write_bytes(ledger.serial(result))
    with pytest.raises(ValueError):ledger.authorize('test')
