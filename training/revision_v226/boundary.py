"""Sensor-only input boundary. Localize in native camera coordinates before encoding."""
from dataclasses import dataclass
import struct

import cv2
import numpy as np

from training.revision_v2.contracts import DEST, PickupV2, check, fingers, array
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.features import wrist_points
from training.revision_v2.sensors import pickup_frame, resize, workspace_camera, wrist_camera
from training.revision_v22.contracts import Observation22

WORKSPACE = (260, 260, 620, 620)
WRIST = (192, 288, 1088, 864)
HAND = (384, 307, 896, 538)


def frozen(a):
    """Detach even from writable base arrays. A policy cannot edit a locked exposure."""
    check(type(a) is np.ndarray, "Unexpected sensor buffer")
    return np.frombuffer(a.tobytes(), a.dtype).reshape(a.shape)


def lock(o):
    check(type(o) is Observation22, "Unexpected sensor fields")
    return Observation22(*(frozen(v) for v in (o.workspace, o.wrist, o.history, o.previous)),
                         o.tick, o.exposure)


def hand_input(o):
    check(type(o) is Observation22 and o.tick == o.exposure, "Fresh hand observation required")
    return frozen(resize(o.wrist, HAND)), frozen(fingers(o.history, np.arange(5), 4))


def _mask_views(o):
    # Sweep the pickup crop over the public tabletop depth interval. The wrist
    # projection depends on q at exposure, never on a stored scene transform.
    cam = workspace_camera(1280, 960)
    wrist = wrist_camera(cam, o.history[-1])
    points = [cam.on_plane((x, y), z)
              for x in WORKSPACE[::2] for y in WORKSPACE[1::2] for z in (0., .04)]
    check(all(((p - wrist.eye) @ wrist.R)[2] > 0 for p in points),
          "Pickup region outside wrist frustum")
    hull = cv2.convexHull(np.rint([wrist.project(p) for p in points]).astype(np.int32))
    mask = np.zeros(o.wrist.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    # A projected station edge can overlap the conservative pickup volume.
    # Remove the entire public 160 x 104 mm station rectangle in that case.
    station = [np.array((DEST[0]+x, DEST[1]+y, z))
               for x in (-.08, .08) for y in (-.052, .052) for z in (0., .04)]
    if all(((p - wrist.eye) @ wrist.R)[2] > 0 for p in station):
        excluded = np.rint([wrist.project(p) for p in station]).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(excluded), 0)
    x, y, right, bottom = WORKSPACE
    ws = np.zeros_like(o.workspace)
    ws[y:bottom, x:right] = o.workspace[y:bottom, x:right]
    wr = cv2.bitwise_and(o.wrist, o.wrist, mask=mask)
    return ws, wr


def _unique(rgb):
    mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (12, 60, 85), (20, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    check(sum(cv2.contourArea(c) >= 80 for c in contours) == 1,
          "Missing or ambiguous pickup")


@dataclass(frozen=True, slots=True)
class Pickup:
    center: tuple
    axis: tuple
    views: np.ndarray
    pixels: np.ndarray
    history: np.ndarray
    previous: np.ndarray

    def goal(self, a):
        check(type(a) is PickupV2, "Unknown goal argument")
        loc = dict(tab_xyz=self.center, tab_axis=self.axis)
        result = grasp_goal(loc, a).astype("<f4").tobytes()
        # Deliberately independent of grasp_goal and PickupV2.normalized.
        x, z = a.x, a.z
        dx, dy = self.axis
        expected = struct.pack("<6f", self.center[0] + dx*x*.001, self.center[1] + dy*x*.001,
                               z*.001, np.arctan2(dy, dx), (x-10)/22, (z-15)/2)
        check(result == expected, "Goal differs from physical intent")
        return result


def localize(o):
    check(type(o) is Observation22 and o.exposure == o.tick, "Fresh pickup observation required")
    ws, wr = _mask_views(o)
    _unique(ws)
    _unique(wr)
    center, axis = pickup_frame(ws, wr, o.history[-1])
    check(np.isfinite(center).all() and np.isclose(np.linalg.norm(axis), 1.)
          and axis[0] >= 0, "Bad pickup geometry")
    crops = np.stack((resize(ws, WORKSPACE), resize(wr, WRIST)))
    return Pickup(tuple(map(float, center)), tuple(map(float, axis)), frozen(crops),
                  frozen(wrist_points(wr)), frozen(o.history), frozen(o.previous))


# This wire carries physical values, never an index into a seven-command bank.
_HEADER = struct.Struct("<4sH")
_ROW = struct.Struct("<dd24sB")


def canonical_panel(panel):
    items = tuple(panel)
    check(0 < len(items) <= 65535 and all(type(a) is PickupV2 for a in items)
          and len(set(items)) == len(items), "Empty or duplicate arguments")
    # Canonicalize integral floats and signed zero before hashing.
    items = tuple(PickupV2(float(a.x) or 0., float(a.z)) for a in items)
    return tuple(sorted(items, key=lambda a: (a.x, a.z)))


def encode_menu(panel, goals, admitted):
    ordered = canonical_panel(panel)
    check(len(panel) == len(goals) == len(admitted), "Incomplete menu")
    rows = dict(zip(panel, zip(goals, admitted, strict=True), strict=True))
    data = [_HEADER.pack(b"G226", len(ordered))]
    for a in ordered:
        goal, ok = rows[a]
        check(type(goal) is bytes and len(goal) == 24 and type(ok) is bool,
              "Bad goal or admission flag")
        array(np.frombuffer(goal, "<f4"), (6,))
        data.append(_ROW.pack(a.x, a.z, goal, ok))
    check(len(set(goals)) == len(goals), "Different arguments collapse to one decoder goal")
    return b"".join(data)


def decode_menu(blob, pickup):
    check(type(blob) is bytes and len(blob) >= _HEADER.size and type(pickup) is Pickup,
          "Malformed menu")
    version, n = _HEADER.unpack_from(blob)
    check(version == b"G226" and n and len(blob) == _HEADER.size + n*_ROW.size,
          "Unknown or truncated menu")
    panel, goals, admitted = [], [], []
    for x, z, goal, ok in _ROW.iter_unpack(blob[_HEADER.size:]):
        a = PickupV2(x, z)
        check(ok in (0, 1) and goal == pickup.goal(a), "Substituted goal or mask")
        panel.append(a)
        goals.append(goal)
        admitted.append(bool(ok))
    check(blob == encode_menu(panel, goals, admitted), "Noncanonical menu")
    return tuple(panel), tuple(goals), tuple(admitted)
