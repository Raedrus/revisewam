import numpy as np
from training.revision_v22.termination_inventory import classify


def test_waiting_for_response_and_event_target_before_last_measurement():
    q=np.zeros((4,9),np.float32)
    q[:,7:]=.01
    u=q[:-1].copy()
    assert classify(q,u,True)['response']=='withheld'
    assert classify(q,u,True)['label']=='abort' and classify(q,u,False)['label'] is None
    u[1:,7:]=.04
    assert classify(q,u,True)['response']=='unanswered'
    q[-1,7:]=.04
    assert classify(q,u,True)==dict(label='abort',response='opened',seen_before_end=False)
    q[-2,7:]=.04
    assert classify(q,u,True)==dict(label='finish',response='opened',seen_before_end=True)
