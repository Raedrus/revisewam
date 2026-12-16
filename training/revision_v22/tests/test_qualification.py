from dataclasses import replace
import pytest
from training.revision_v21.events import Event
from training.revision_v22.events import SKILLS,Outcome,Scope
from training.revision_v22.qualification import BlindPair,Competence,visual,summarize
from training.revision_v22.contracts import PANEL,digest


def key(i):
    return digest(str(i).encode())


def test_across_family_or_genuine_miss_shortage():
    panel=[BlindPair(key(i),key(('g',i)),'IO','execution',y,y,True)
           for i,y in enumerate(['s']*12+['m']*4)]
    assert visual(panel)['passed']
    assert not visual(panel[:-1])['passed']
    assert not visual(panel[:-1]+[replace(panel[-1],answer='s')])['passed']
    assert not visual(panel[:-2]+[replace(r,answer='u') for r in panel[-2:]])['passed']
    with pytest.raises(ValueError):
        visual(panel[:-1]+[replace(panel[-1],family='OI')])


def test_whole_seven_intent_groups_and_no_assisted_win():
    ok=Event(True,0,'synthetic')
    e=Outcome(Scope(SKILLS,True),*[ok]*9,'s',2,())
    rows=[Competence(key((n,i)),key(n),'flat2',key('frozen'),'IO',(p.x,p.z),
           e,'withdrawn',p.x,False,0,0,10,True) for n in range(6) for i,p in enumerate(PANEL)]
    response={skill:.001 for skill in SKILLS}
    result=summarize(rows,response)
    assert result['screened'] and result['seated']==42 and not result['promotion']
    assert not summarize(rows,{})['screened']
    assert not summarize(rows[:-1]+[replace(rows[-1],assistance=1)],response)['screened']
    with pytest.raises(ValueError):
        summarize(rows[:-1],response)
    with pytest.raises(ValueError):
        summarize(rows[:-1]+[replace(rows[-1],family='free')],response)
