import io
import pytest
import numpy as np
from training.revision_v21.inspector_rgb import FIELDS
from training.revision_v22.reviewer import clean_parameters
from training.revision_v22.contracts import digest


def test_reject_auxiliary_targets_even_at_unchanged_interface():
    def encode(aux,disabled):
        p={k:np.zeros(s) for k,s in FIELDS.items()}
        p['weights'][0,1]=aux
        p['use_mm'][0]=not disabled
        dest=io.BytesIO()
        np.savez(dest,**p)
        return dest.getvalue()
    legal=encode(0,True)
    clean_parameters(legal,digest(legal))
    for corrupt in (encode(1,False),encode(1,True),encode(0,False)):
        with pytest.raises(ValueError):
            clean_parameters(corrupt,digest(corrupt))
    with pytest.raises(ValueError):
        clean_parameters(legal,'0'*64)
