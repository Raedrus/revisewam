import inspect
import numpy as np
from training.revision_v224 import collect,resume
from training.revision_v2.contracts import PickupV2


def test_execute_import_and_identical_motion():
    assert resume.PickupV2 is PickupV2
    assert inspect.getsource(collect.execute)==inspect.getsource(resume.execute)
    assert inspect.getsource(collect.acquire)==inspect.getsource(resume.acquire)


def test_real_public_goal_is_constructed_in_entry(monkeypatch,tmp_path):
    class Env:
        def prepare(self,r):return None
    class Mock:
        def __init__(self,env,folder,initial,kind):
            self.targets=[]
            self.env=env
        def finish(self,status):assert status=='lift_failed'
    class B:identity='bound'
    def policy(t,intent,agent):
        assert intent==PickupV2(12,17)
        agent.started.add(0)
        return 'lift_failed'
    monkeypatch.setattr(resume,'Trace',Mock)
    monkeypatch.setattr(resume.executor,'run_policy',policy)
    assert resume.execute(Env(),tmp_path,{'goal':[12,17]},B(),None)=='lift_failed'
