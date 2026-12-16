"""Encode the numpy indices returned by the locked veto check as JSON integers."""
import sys
import numpy as np
from . import veto


def normalized():
    raw=veto.reconstruct()
    return {k:(int(v) if isinstance(v,np.integer) else v) for k,v in raw.items()}


if __name__=='__main__':
    value=normalized()
    if sys.argv[1:]==['record']:
        veto.check(not veto.d.RESULT.exists() and not veto.d.INDEX.exists(),'Late repair')
        veto.publish(veto.RECEIPT,value)
    elif sys.argv[1:]==['verify']:veto.check(value==veto.load(veto.RECEIPT),'Veto receipt changed')
    else:raise ValueError('Unknown operation')
