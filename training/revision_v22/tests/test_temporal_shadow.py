import numpy as np
import pytest
from training.revision_v22.temporal_shadow import compare


def test_shadow_retains_missed_requests_and_rejects_factual_disagreement():
    a=np.array([.002,.023,.035])
    b=np.array([.002,.005,.006])
    evidence=compare(a,b,b,'temporal')
    assert evidence['first_difference']==1==evidence['request_disagreement']
    assert evidence['parent']['first']==1 and evidence['temporal']['first'] is None
    assert evidence['any_shadow_request']
    with pytest.raises(ValueError):compare(a,b,a,'temporal')
    with pytest.raises(ValueError):compare(a,b,b+np.nan,'temporal')
    boundary=np.array([.002,.022501,.035])
    actual=np.array([.002,.0224995,.035])
    with pytest.raises(ValueError):compare(boundary,b,actual,'parent')
