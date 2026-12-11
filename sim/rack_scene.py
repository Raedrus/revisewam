"""Adjustable receiving fixture and loose long tab for the fixture-transfer scene."""

from math import cos, isfinite, radians, sin

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from pxr import Gf, UsdGeom, UsdPhysics

from .scene import PandaTabletopScene, fixed_box, material
from .wrist_mount import DEFAULT_WRIST


TAB_SIZE = (.090, .024, .012)
TAB_START = (.468, -.105, .008)
# Fixed, open-gripper pre-pickup inspection pose in Panda joint order.
PREVIEW_ARM = (-.5874866, .4357667, .1573176, -2.094229, -.1141569, 2.5221764, 1.5682851)


def colliding_prism(stage, path, outline, bottom, top, color):
    """Extrude a counterclockwise polygon; use the same convex solid for display and contact."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    count = len(outline)
    points = [Gf.Vec3f(px, py, h) for h in (bottom, top) for px, py in outline]
    faces = [list(reversed(range(count))), list(range(count, 2*count))]
    for i in range(count):
        j = (i+1) % count
        faces.append([i, j, j+count, i+count])
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    sim_utils.define_collision_properties(path, sim_utils.CollisionPropertiesCfg(
        contact_offset=.001, rest_offset=0.))
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    finish = material(color)
    finish.func(path + "/Finish", finish)
    sim_utils.bind_visual_material(path, path + "/Finish")


class RackScene(PandaTabletopScene):
    """The lip changes finger clearance while leaving the tab's seating envelope open."""

    def __init__(self, width, height, *, fixture="A", side="right", lip="near", tab_yaw=0.,
                 wrist_profile=DEFAULT_WRIST, workspace_profile="front_high_72"):
        if fixture not in ("A", "B") or side not in ("left", "right") or lip not in ("near", "far"):
            raise ValueError("Expected fixture A/B, workspace side left/right and lip near/far")
        if not isfinite(tab_yaw):
            raise ValueError("The initial tab angle must be finite")
        self.fixture, self.side, self.lip = fixture, side, lip
        self.tab_yaw = tab_yaw
        super().__init__(width, height, wrist_profile=wrist_profile,
                         workspace_profile=workspace_profile, arm_start=PREVIEW_ARM)

    def _spawn_fixture(self):
        # x runs along the tab. +x is the near end in the front workspace view.
        cx, cy = .340, (.115 if self.side == "right" else -.115)
        length, width, guide_x = (.132, .069, .035) if self.fixture == "A" else (.142, .078, .038)
        floor = .009
        steel, dark, guide = (.24, .35, .44), (.095, .15, .19), (.40, .47, .52)
        brass = (.71, .39, .09)
        path = "/World/Fixture"

        def box(name, size, x, y, bottom, color):
            fixed_box(f"{path}/{name}", size, (cx+x, cy+y, bottom+size[2]/2), color)

        box("Body", (length, width, .007), 0, 0, 0, steel)
        box("Seat", (.096, .029, .002), 0, 0, .007, dark)
        # Low triangular locator mates with the clipped corner. Its position
        # relative to the seat is identical for both removable-lip settings.
        key = [(cx+.047, cy+.0057), (cx+.047, cy+.014), (cx+.0387, cy+.014)]
        colliding_prism(self.sim.get_initial_stage(), path + "/CornerKey", key,
                        floor-.001, floor+.006, guide)
        for direction, end in ((-1, "Far"), (1, "Near")):
            box(f"EndStop{end}", (.004, .030, .008), direction*.049, 0, floor-.002, guide)
            # Interrupted guides leave the grasping zone accessible to both jaws.
            for flank, label in ((-1, "L"), (1, "R")):
                box(f"Guide{end}{label}", (.015, .005, .011), direction*guide_x,
                    flank*.0165, floor-.002, guide)
        lip_x = .012 if self.lip == "near" else -.012
        # The inward ledge ends 2.5 mm outside the tab's edge. A jaw alongside
        # the tab can hit it even though the bare tab fits through the opening.
        box("LipPost", (.017, .009, .024), lip_x, .023, .007, brass)
        box("LipLedge", (.017, .013, .004), lip_x, .021, .031, brass)
        for i, dx in enumerate((-1, 1)):
            for j, dy in enumerate((-1, 1)):
                screw = sim_utils.CylinderCfg(radius=.003, height=.0006,
                                               visual_material=material(dark))
                screw.func(f"{path}/Fastener{i}{j}", screw,
                           translation=(cx+dx*(length/2-.008), cy+dy*(width/2-.008), .0073))

    def _spawn_payload(self):
        # One clipped corner makes the ends distinguishable without a painted
        # grasp label. The visible convex mesh is also the collision hull.
        stage = self.sim.get_initial_stage()
        path = "/World/Tab"
        root = UsdGeom.Xform.Define(stage, path)
        root.AddTranslateOp().Set(Gf.Vec3d(*TAB_START))
        root.AddRotateZOp().Set(self.tab_yaw)
        x, y, z = (s/2 for s in TAB_SIZE)
        outline = [(-x+.002,-y), (x-.002,-y), (x,-y+.002), (x,y-.007),
                   (x-.007,y), (-x+.002,y), (-x,y-.002), (-x,-y+.002)]
        shape = path + "/Metal"
        colliding_prism(stage, shape, outline, -z, z, (.77, .29, .105))
        sim_utils.define_rigid_body_properties(path, sim_utils.RigidBodyPropertiesCfg())
        sim_utils.define_mass_properties(path, sim_utils.MassPropertiesCfg(mass=.047))
        friction = sim_utils.RigidBodyMaterialCfg(static_friction=.75, dynamic_friction=.60)
        friction.func(path + "/Friction", friction)
        sim_utils.bind_physics_material(shape, path + "/Friction")
        half_angle = radians(self.tab_yaw)/2
        initial = RigidObjectCfg.InitialStateCfg(pos=TAB_START, rot=(cos(half_angle),0.,0.,sin(half_angle)))
        return RigidObject(RigidObjectCfg(prim_path=path, init_state=initial))


def capture_preview(args, app):
    import json
    from PIL import Image
    import numpy as np
    from omni.physx import get_physx_interface
    from .scene import PHYSICS_DT, CONTROL_DECIMATION

    scene = RackScene(args.width, args.height, fixture=args.fixture, side=args.rack_side,
                      lip=args.lip_end, tab_yaw=args.tab_yaw, wrist_profile=args.wrist_profile or DEFAULT_WRIST,
                      workspace_profile=args.workspace_profile or "front_high_72")
    rest = scene.robot.data.default_joint_pos.clone()
    for _ in range(24):
        scene.step(rest, render=False)
    # Publish dynamics to the renderer, then let both RTX products settle at a
    # single stopped physics tick. No policy, scoring sensor or task trial runs.
    get_physx_interface().update_transformations(False, True)
    for _ in range(30):
        scene.sim.render()
    observation = scene.observe()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, pixels in observation["rgb"].items():
        if pixels.shape != (args.height, args.width, 3) or pixels.dtype != np.uint8 or pixels.std() < 4:
            raise RuntimeError(f"Invalid {name} RGB frame")
        Image.fromarray(pixels).save(args.output / f"{name}.png")
    receipt = {
        "capture": "stationary pre-pickup scene preview", "fixture": scene.fixture,
        "workspace_side": scene.side, "lip_end": scene.lip, "initial_tab_yaw_deg": scene.tab_yaw,
        "tab_dimensions_m": TAB_SIZE, "workspace_profile": scene.workspace_profile,
        "wrist_profile": scene.wrist_profile, "resolution_wh": [args.width, args.height],
        "physics_control_tick": observation["step"],
        "time_s": observation["step"] * PHYSICS_DT * CONTROL_DECIMATION,
        "joint_order": scene.robot.joint_names, "measured_joints": observation["joint_positions"],
        "images": {name: f"{name}.png" for name in observation["rgb"]},
    }
    (args.output / "capture.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"RACK_PREVIEW_OK {args.output.resolve()}", flush=True)
    if args.gui:
        while app.is_running():
            if scene.sim.is_playing():
                scene.step(rest)
            else:
                scene.sim.render()
