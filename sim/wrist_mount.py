"""Hand-local optical extrinsics for the Panda wrist camera (metres, ROS axes)."""
from math import atan2, cos, sin, sqrt

LEGACY_WRIST = "oblique_v1"
DEFAULT_WRIST = "symmetric_v2"
GRASP_CENTER_HAND_M = (0.0, 0.0, 0.1034)
SYMMETRIC_EYE_HAND_M = (0.100, 0.0, 0.025)

# The finger joints translate along ±hand Y. Optical +X points along −hand Y;
# optical +Z points from the eye toward the midpoint of the two inner pad faces.
_half_tilt = atan2(SYMMETRIC_EYE_HAND_M[0], GRASP_CENTER_HAND_M[2] - SYMMETRIC_EYE_HAND_M[2]) / 2
_c, _s = cos(_half_tilt) / sqrt(2), sin(_half_tilt) / sqrt(2)
WRIST_MOUNTS = {
    DEFAULT_WRIST: (SYMMETRIC_EYE_HAND_M, (_c, _s, -_s, -_c)),
    LEGACY_WRIST: ((0.070, 0.070, 0.065), (0.87924512, 0.26458007, -0.39594292, -0.01245168)),
}
