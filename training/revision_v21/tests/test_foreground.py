import cv2
import numpy as np
from training.revision_v21.foreground import component,windows


def example():
    image=np.full((704,704,3),120,np.uint8)
    image[180:590,275:410]=[220,157,82]
    return image


def test_foreign_region_at_boundary_is_not_occlusion():
    x=example()
    keep=component(x)
    assert keep.clear
    x[641:,500:570]=[220,157,82]
    now=component(x)
    assert now.clear and now.distractors==63*70
    assert np.array_equal(now.mask,keep.mask)
    x[590:,275:410]=[220,157,82]
    assert component(x).state=="crop_edge"


def test_partial_missing_ambiguous_and_housing_clipped():
    x=example()
    x[:400]=0
    assert component(x).state=="missing"
    x=example()
    x[120:181,275:410]=[220,157,82]
    assert component(x).state=="housing"
    x=example()
    x[180:590,30:180]=[220,157,82]
    assert component(x).state=="ambiguous"
    x=example()
    x[:]=128
    assert not component(x).clear
    blank=np.zeros((960,1280,3),np.uint8)
    assert windows(blank,blank,np.zeros((5,9),np.float32))[2].tolist()==[0.,0.,1.]
