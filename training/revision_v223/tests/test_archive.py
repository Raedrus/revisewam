import numpy as np
import pytest
from training.revision_v223.archive import validate,SCHEMA


def test_role_and_time_allowlist():
    def make(which):return {k:np.zeros(shape,dtype='float32') for k,shape in SCHEMA[which].items()}
    x=make('reset')
    h=make('hand')
    validate('reset',x)
    validate('lift',h)
    validate('arrival',h)
    for name,invalid in [('reset',dict(x,**h)),('reset',dict(x,slot=np.array(0))),
           ('arrival',dict(h,goal=x['localized_intent'])),('arrival',dict(h,success=True)),
           ('lift',dict(h,grade=False)),('future',x)]:
        with pytest.raises(ValueError):validate(name,invalid)
