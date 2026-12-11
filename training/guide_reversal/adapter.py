"""Independent longitudinal coordinates for Fixture A's two guide ends."""
import sys

from .protocol import LEGACY

sys.path.append(str(LEGACY))
from adjustable import AdjustableA, write_pose  # frozen setup and kinematic writer


def positions(parts, center_y, lip_x_mm, negative_guide_abs_mm, positive_guide_abs_mm):
    if lip_x_mm not in (24, 32) or not all(
        24 <= value <= 35 for value in (negative_guide_abs_mm, positive_guide_abs_mm)
    ):
        raise ValueError("Geometry is outside the guide reversal grid")
    x_offsets = {"Lip": lip_x_mm, "GuideFar": -negative_guide_abs_mm,
                 "GuideNear": positive_guide_abs_mm}
    return {
        name: (.340 + next(mm for prefix, mm in x_offsets.items() if name.startswith(prefix)) / 1000,
               center_y + y, z)
        for name, (_, _, y, z) in parts.items()
    }


class GuideReversalA(AdjustableA):
    def move(self, lip_x_mm, negative_guide_abs_mm, positive_guide_abs_mm):
        from pxr import Gf

        commanded = positions(self.parts, self.cy, lip_x_mm, negative_guide_abs_mm, positive_guide_abs_mm)
        for name, xyz in commanded.items():
            collider, visual, _, _ = self.parts[name]
            write_pose(collider, xyz, reset_velocity=False)
            visual.Set(Gf.Vec3d(*xyz))
        return commanded
