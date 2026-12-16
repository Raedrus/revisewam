"""Two removable neighboring connector housings on the edge of a keyed carrier.

All lengths here are design dimensions. They are never transmitted to a model.
No branch depends on a grasp, an outcome, or a measured trajectory.
"""

from itertools import combinations
from unittest.mock import patch

TRACKS = {"west": -12, "east": 12}
FEEDS = {"open": None, "g16": 16, "g4": 4}
GAP = 32
MODULE = (30, 15, 17)
GUIDE_X = 38
STATION = (340, 115)
COLOR = (0.22, 0.43, 0.38)


def modules(track):
    center = TRACKS[track]
    sx, sy, sz = MODULE
    return {
        key: (MODULE, (center + d * (GAP + sx) / 2, -27.5, 7 + sz / 2))
        for key, d in (("SocketL", -1), ("SocketR", 1))
    }


def design_checks():
    """Clearance for the bare workpiece only. Does not predict finger contact."""
    out = {}
    for track, x in TRACKS.items():
        solids = modules(track)
        widths = []
        for size, mid in solids.values():
            x0, y0, z0 = mid
            a, b, c = size
            if not (
                abs(x0) + a / 2 <= 71
                and abs(y0) + b / 2 <= 39
                and z0 - c / 2 == 7
                and y0 + b / 2 <= -20
                and abs(y0) - b / 2 > 14 + 5
            ):
                raise ValueError("Outside base or occupied seat")
            widths.append([x0 - a / 2, x0 + a / 2])
        lo, hi = widths[0][1], widths[1][0]
        if hi - lo != GAP or lo + hi != 2 * x:
            raise ValueError("Incorrect mounting")
        out[track] = dict(
            footprints_x_mm=widths,
            opening_mm=[lo, hi],
            gap_mm=hi - lo,
            outside_tab_mm=20 - 12,
            outside_clear_seat_mm=20 - 14,
        )
    return out


def prepare(env, row):
    if row["gap"] != FEEDS[row["mode"]]:
        raise ValueError("Different source hardware")
    return env.prepare(dict(mode="free", gap=row["gap"], jitter=row["jitter"]))


def make(track):
    from sim import rack_scene
    from sim.revisewam_v2 import preparation as setup
    from sim.scene import fixed_box

    design_checks()
    parts = modules(track)
    original = setup.add_parts
    emitted = {}

    def on_base(scene):
        original(scene)
        for key, (size, xyz) in parts.items():
            world = [(v + o) / 1000 for v, o in zip(xyz, (*STATION, 0), strict=True)]
            fixed_box("/World/Fixture/" + key, tuple(v / 1000 for v in size), tuple(world), COLOR)
            emitted[key] = 1

    def symmetric(path, size, center, color):
        key = path.split("/")[-1]
        if key.startswith("Guide"):
            if key not in ("GuideFarL", "GuideNearL", "GuideFarR", "GuideNearR"):
                raise ValueError("Unexpected guide")
            sign = -1 if key.startswith("GuideFar") else 1
            center = ((STATION[0] + sign * GUIDE_X) / 1000, center[1], center[2])
            emitted[key] = 1
        fixed_box(path, size, center, color)

    # Use the existing camera, collision materials, base, keyed seat, end stops and lip.
    # The factory's nominal IO guide offsets are both replaced by the same B spacing.
    with patch.object(rack_scene, "fixed_box", symmetric), patch.object(
        setup, "add_parts", on_base
    ):
        env = setup.make("IO")
    if set(emitted) != {"SocketL", "SocketR", "GuideFarL", "GuideNearL", "GuideFarR", "GuideNearR"}:
        raise ValueError("Incomplete carrier assembly")
    return env
