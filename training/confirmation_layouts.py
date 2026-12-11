"""Fixed fresh room layouts for final confirmation; never used in training or selection."""
import random
def confirmation_layouts():
    r=random.Random(827345)
    return [dict(split="confirmation",layout_id=f"confirmation_{i:02}",cube_offset_xy_m=[r.uniform(-.03,.03) for _ in range(2)],
                 pad_offset_xy_m=[r.uniform(-.03,.03) for _ in range(2)],wall_height_m=r.uniform(.08,.14)) for i in range(1,25)]
