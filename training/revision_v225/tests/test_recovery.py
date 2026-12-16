import numpy as np
import pytest
from training.revision_v225 import recovery as r


def test_ack_unchanged_and_array(monkeypatch):
    u=np.linspace(-.7,.7,9,dtype=np.float32)
    q=u+.001
    def read(self,command):
        self.rows.append(command.tolist())
        return q
    monkeypatch.setattr(r.Logged,'step',read)
    record=r.FloatReadback(None)
    assert record.step(u) is q
    assert record.rows[-1].tolist()==u.tolist()
    assert record.rows[-1].tobytes()==u.tobytes()
    with pytest.raises(ValueError):r.canonical([1./3]*9)
    with pytest.raises(ValueError):r.canonical([0.]*8)
    with pytest.raises(ValueError):r.canonical([np.nan]*9)
