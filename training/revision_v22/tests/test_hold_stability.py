import numpy as np
from training.revision_v22 import hold_stability as study


def test_edge_ignores_off_hand_distractor():
    im=np.zeros((128,128,3),np.uint8)
    assert study.edge(im) is None
    im[35:,50:78]=[230,168,90]
    im[2:127,:25]=[230,168,90]
    assert np.allclose(study.edge(im),[35,63.5])
    im[33:,50:78]=[230,168,90]
    assert study.edge(im)[0]==33


def test_no_evidence_from_lone_parent_or_missing_edges():
    rows=[dict(requested=True,partial=0,parent=str(i//4),movement=None,early_loss=False,
               xy_mm=0.,dz_mm=0.,angle_deg=0.) for i in range(12)]
    for row in rows[:4]:row['movement']=[3.,0.]
    assert not study.summarize(rows)['sufficient']
    rows[7]['movement']=[0.,2.]
    assert study.summarize(rows)['sufficient']
