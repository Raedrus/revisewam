"""Fixed input stressors. The geometry reader is passed only the resulting frames and joints."""
import numpy as np
from training.revision_v21.foreground import crop_pair
from training.revision_v2.contracts import check

MODES=('untouched','cover20','cover35','blackout')

def cases(obs):
    w,s,h=obs
    _,parts,_=crop_pair(w,s,h)
    part=parts[0]
    yield 'untouched',obs
    if part.clear:
        rows=np.where(part.mask)[0]
        lo,hi=int(rows.min()+176),int(rows.max()+177)
        for name,ratio in [('cover20',.2),('cover35',.35)]:
            edge=round(lo+ratio*(hi-lo))
            copy=w.copy()
            copy[:edge]=185
            yield name,(copy,s,h)
    yield 'blackout',(np.zeros_like(w),s,h)
