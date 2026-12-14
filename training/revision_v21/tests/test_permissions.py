import ast
from pathlib import Path
from dataclasses import fields
import numpy as np
import pytest
from training.revision_v21.contracts import HERE,Observation21
from training.revision_v21.journal import claim,consumed
from training.revision_v21.roles import config
from training.revision_v21.review import Review21


def test_no_evaluator_on_learning_or_inference_paths():
    # Static first-party import check supplements the live isolated broker.
    denied={"isaacsim","isaaclab","sim.scene","sim.rack_scene","training.rack_skills",
          "training.revision_v2.evaluate","training.fixture_seat_evaluation","training.revision_v21.audit",
          "training.revision_v21.external","audit","external","terminal"}
    units=["actors","motor_worker","belief","router","planner","forecast","relabel","review","review_fit",
           "rollout","fit_place","fit_actor","events","handoff","monitor","forks","compatibility","bridge"]
    for stem in units:
        root=ast.parse((HERE/(stem+".py")).read_text())
        for item in ast.walk(root):
            names=[]
            if isinstance(item,ast.ImportFrom):
                names=[item.module] if item.module else [x.name for x in item.names]
            if isinstance(item,ast.Import):
                names=[x.name for x in item.names]
            for name in names:
                assert not any(name==s or name.startswith(s+".") for s in denied),(stem,name)
    assert {f.name for f in fields(Review21)}=={"empty_near","empty_top","settled_near","settled_top"}


def test_no_reissue_after_partial_write(tmp_path):
    path=tmp_path/"trial"
    row=dict(slot="frozen",role="actor_valid")
    key="registered"
    assert not consumed(path,row,key)
    claim(path,row,key)
    with pytest.raises(ValueError,match="Charged incomplete"):
        consumed(path,row,key)
    with pytest.raises(FileExistsError):
        claim(path,row,key)


def test_future_and_stale_image():
    img=np.zeros((960,1280,3),np.uint8)
    q=np.zeros((5,9),np.float32)
    for tick,exposure in ((2,3),(4,1),(-1,-1)):
        with pytest.raises(ValueError):
            Observation21(img,img,q,q[-1],tick,exposure)
    assert Observation21(img,img,q,q[-1],4,2).age==2
    with pytest.raises(TypeError):
        Observation21(img,img,q,q[-1],4,2,fixture="IO")
