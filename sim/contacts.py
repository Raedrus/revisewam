"""PhysX contact events sampled after each physics step, including sleeping contacts."""
from functools import lru_cache

import numpy as np
import omni.usd
from omni.physx import get_physx_simulation_interface
from omni.physx.bindings._physx import ContactEventType
from pxr import PhysicsSchemaTools, PhysxSchema


@lru_cache(maxsize=512)
def body_kind(path_id):
    path = str(PhysicsSchemaTools.intToSdfPath(path_id)).split("/")
    if path[1:3] == ["World", "Panda"] and len(path) > 3:
        if path[3] in {"panda_hand", "panda_leftfinger", "panda_rightfinger"}:
            return "gripper"
    return {"Cube": "cube", "Divider": "wall", "Top": "table", "TargetPad": "pad"}.get(
        "Top" if path[1:4] == ["World", "Table", "Top"] else (path[2] if len(path) > 2 else ""))


PAIR_BITS = {frozenset(pair): 1 << i for i, pair in enumerate((
    ("cube", "wall"), ("gripper", "wall"), ("cube", "gripper"), ("cube", "table"), ("cube", "pad")))}
CUBE_GRIPPER_BIT = PAIR_BITS[frozenset(("cube", "gripper"))]


@lru_cache(maxsize=512)
def finger_bit(path_id):
    path = str(PhysicsSchemaTools.intToSdfPath(path_id)).split("/")
    if path[1:3] == ["World", "Panda"] and len(path) > 3:
        return {"panda_leftfinger": 1, "panda_rightfinger": 2}.get(path[3], 0)
    return 0


class ContactLog:
    def __init__(self):
        stage = omni.usd.get_context().get_stage()
        for path in ["/World/Cube"] + ["/World/Panda/" + name for name in
                                      ("panda_hand", "panda_leftfinger", "panda_rightfinger")]:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise ValueError(f"Missing contact reporter body {path}")
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
        self.active = {}
        self.record_fingers = False
        self.record_contact_points = False
        self.active_fingers = {}
        self.active_finger_points = {}
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._update)

    def _update(self, headers, data):
        for h in headers:
            key = tuple(sorted((h.collider0, h.collider1)))
            if h.type == ContactEventType.CONTACT_LOST:
                self.active.pop(key, None)
                self.active_fingers.pop(key, None)
                self.active_finger_points.pop(key, None)
                continue
            a = body_kind(h.actor0) or body_kind(h.collider0)
            b = body_kind(h.actor1) or body_kind(h.collider1)
            bit = PAIR_BITS.get(frozenset((a, b)))
            if bit:
                self.active[key] = bit
            if self.record_fingers and bit == CUBE_GRIPPER_BIT:
                fingers = finger_bit(h.actor0) | finger_bit(h.actor1) | finger_bit(h.collider0) | finger_bit(h.collider1)
                if fingers:
                    self.active_fingers[key] = fingers
                    if self.record_contact_points and fingers in (1, 2) and h.num_contact_data:
                        points = []
                        for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                            point = data[i].position
                            points.append((point[0], point[1], point[2]))
                        self.active_finger_points[key] = fingers, points

    def mask(self):
        value = 0
        for bit in self.active.values():
            value |= bit
        return value

    def finger_mask(self):
        value = 0
        for bit in self.active_fingers.values():
            value |= bit
        return value

    def contact_opposition(self, center):
        """Maximum opposing alignment of left and right contact points around the cube center."""
        left = [p for finger, points in self.active_finger_points.values() if finger == 1 for p in points]
        right = [p for finger, points in self.active_finger_points.values() if finger == 2 for p in points]
        if not left or not right:
            return 0.
        vectors = [np.asarray(points) - center for points in (left, right)]
        directions = [v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-8) for v in vectors]
        return float(np.clip(-(directions[0] @ directions[1].T).min(), 0, 1))
