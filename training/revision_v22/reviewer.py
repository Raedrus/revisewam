"""RGB-only, post-settlement reviewer. Physical and task verdicts are separate processes."""
from contextlib import contextmanager
from dataclasses import dataclass
import numpy as np
from training.revision_v21.contracts import REPORT as PREVIOUS
from training.revision_v21.inspector_rgb import SHAPE,decode
from training.revision_v21.face_isolation import isolated
from .contracts import ROOT,digest,verify,load,check

FREEZE=PREVIOUS/'face-freeze-authority.json'
IDENTITY='ba95f513549f6addce38e4dece769c3aadd4c50ac48c7f4aa862340a48574d42'


def clean_parameters(blob,expected):
    check(digest(blob)==expected,'Changed visual weights')
    model=decode(blob)
    check(model['use_mm'][0]==0 and not model['weights'][:,1:].any(),'Forbidden auxiliary supervision')


def verify_reviewer():
    from training.revision_v21.face_fit import WEIGHTS,CALIB,FIT,BLIND
    check(digest(FREEZE)==IDENTITY,'Unknown reviewer lineage')
    verify(ROOT,load(FREEZE)['sources'])
    fit=load(FIT)
    check(fit['n']==48 and fit['mode']=='anonymous visual fit only' and
          fit['blind']==digest(BLIND) and fit['value_sha']==digest(CALIB),'Unverified optical fit')
    clean_parameters(WEIGHTS.read_bytes(),fit['visual_sha'])
    return digest(WEIGHTS.read_bytes()+CALIB.read_bytes())


@dataclass(frozen=True,slots=True)
class Review:
    pixels:str
    instrument:str
    answer:str


@contextmanager
def clean():
    """Only the frozen face call leaves this port. Unknowns have no fallback."""
    identity=verify_reviewer()
    with isolated() as invoke:
        def read(rgb):
            check(type(rgb) is np.ndarray and rgb.shape==SHAPE and rgb.dtype==np.uint8,
                  'Expected anonymous pre/settled RGB only')
            view=rgb.copy(order='C')
            answer=invoke(view)['face']
            check(answer in ('s','m','u'),'Unknown feedback code')
            return Review(digest(view.tobytes()),identity,answer)
        yield read
