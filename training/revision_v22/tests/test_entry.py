from collections import Counter
from training.revision_v22 import entry
from training.revision_v22.entry_audit import summarize,RULE
from training.revision_v22.contracts import load


def test_split_cost_and_exclusions():
    rows=entry.assign(load(entry.PLAN),set())
    def jitter(role):return {tuple(r['jitter']) for r in rows if r['role']==role}
    assert len(jitter('natural'))==4 and len(jitter('induced'))==8
    assert jitter('natural').isdisjoint(jitter('induced'))
    assert set(Counter(r['match'] for r in rows if r['role']=='natural').values())=={5}
    assert all(not r['shift_mm'] for r in rows if r['role']=='natural')
    assert all(abs(r['shift_mm'])>10 for r in rows if r['role']=='induced')


def test_valid_coverage_cannot_replace_known_invalids():
    rule=load(RULE)['qualification']
    rows=[dict(group=i%4,reference=dict(valid=True,center=[0,0,0]),
               motion=dict(reached=True,lift=True,status='complete'),
               sensors={'partial':dict(center=[0,0,0],admit=True,blackout=None,occlude=None,
                                        truncate=False)}) for i in range(16)]
    assert summarize(rows,'partial',rule)['unmet']==['natural_invalids']
    rows[0]['reference']['valid']=rows[1]['reference']['valid']=False
    assert not summarize(rows,'partial',rule)['eligible']
    rows[0]['sensors']['partial']['admit']=rows[1]['sensors']['partial']['admit']=None
    assert summarize(rows,'partial',rule)['eligible']
    rows[2]['reference']['valid']=None
    assert not summarize(rows,'partial',rule)['eligible']


def test_paired_initial_conditions_only():
    from training.revision_v22.entry_audit import MATCH,compatible
    start=dict(tab_xyz=[.35,.1,.01],tab_axis=[1.,0.],joints=[.1]*9)
    limits=load(MATCH)['matching']
    assert compatible(start,start,limits)
    for change in (dict(tab_xyz=[.354,.1,.01]),dict(tab_axis=[0.,1.]),dict(joints=[.102]*9)):
        assert not compatible(start,start|change,limits)
