"""One Franka Panda carrying task. Import after starting the Isaac application."""
from pathlib import Path

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

from .cameras import aim_workspace, make_cameras, read_rgb
from .wrist_mount import DEFAULT_WRIST

from .workspace_mount import WORKSPACE_MOUNTS

ROBOT_PATH = "/World/Panda"
HAND_PATH = ROBOT_PATH + "/panda_hand"
CUBE_START = (0.43, -0.16, 0.029)
PAD_CENTER = (0.46, 0.19, 0.005)
PAD_SIZE = (0.17, 0.16, 0.01)
GOAL_SIDE = 0.07  # Inner edge of the painted square, in metres.
DIVIDER_CENTER = (0.46, 0.01, 0.055)
DIVIDER_SIZE = (0.27, 0.018, 0.11)
CUBE_SIDE = 0.05
PHYSICS_DT = 1 / 120
CONTROL_DECIMATION = 4


def material(color):
    return sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.65)


def fixed_box(path, size, center, color):
    cfg = sim_utils.CuboidCfg(
        size=size, collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=material(color),
    )
    cfg.func(path, cfg, translation=center)


def mark_goal_square(center):
    x, y, z = center
    stroke = 0.006
    offset = (GOAL_SIDE + stroke) / 2
    paint_z = z + PAD_SIZE[2] / 2 + 0.0001
    ink = material((0.012, 0.045, 0.055))
    # The strips sit outside the valid square and have no collision geometry.
    for name, dx, dy, length_x, length_y in (
        ("West", -offset, 0, stroke, GOAL_SIDE),
        ("East", offset, 0, stroke, GOAL_SIDE),
        ("South", 0, -offset, GOAL_SIDE + 2 * stroke, stroke),
        ("North", 0, offset, GOAL_SIDE + 2 * stroke, stroke),
    ):
        strip = sim_utils.CuboidCfg(size=(length_x, length_y, 0.0002), visual_material=ink)
        strip.func(f"/World/GoalOutline/{name}", strip, translation=(x + dx, y + dy, paint_z))


class PandaTabletopScene:
    """Franka bench, synchronized RGB sensors and a resettable rigid workpiece."""

    def __init__(self, width, height, *, wrist_profile, workspace_profile, record_contacts=False,
                 arm_start=None, compare_workspace_profile=None):
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=PHYSICS_DT, render_interval=CONTROL_DECIMATION, device="cpu", use_fabric=False,
        ))
        self.workspace_profile = workspace_profile
        eye, look = WORKSPACE_MOUNTS[workspace_profile]
        self.sim.set_camera_view(eye, look)
        fixed_box("/World/Floor", (60, 60, 0.06), (0, 0, -0.81), (0.14, 0.17, 0.20))
        fixed_box("/World/Table/Top", (1.18, 0.88, 0.055), (0.30, 0, -0.0275),
                  (0.57, 0.49, 0.39))
        for i, x in enumerate((-0.23, 0.83)):
            for j, y in enumerate((-0.38, 0.38)):
                fixed_box(f"/World/Table/Leg_{i}_{j}", (0.045, 0.045, 0.73),
                          (x, y, -0.42), (0.19, 0.22, 0.26))
        self._spawn_fixture()
        light = sim_utils.DomeLightCfg(intensity=950, color=(0.98, 0.98, 1.0))
        light.func("/World/Sky", light)
        key = sim_utils.DistantLightCfg(intensity=1150, angle=2.0)
        key.func("/World/KeyLight", key, orientation=(0.88, 0.26, -0.39, 0.06))

        robot_cfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path=ROBOT_PATH)
        robot_cfg.spawn.usd_path = str(Path(__file__).resolve().parent / "assets/panda.usd")
        robot_cfg.init_state.joint_pos["panda_joint1"] = -0.30
        if arm_start is not None:
            for i, value in enumerate(arm_start, start=1):
                robot_cfg.init_state.joint_pos[f"panda_joint{i}"] = value
        self.robot = Articulation(robot_cfg)
        self.payload = self._spawn_payload()
        self.wrist_profile = wrist_profile
        self.cameras = make_cameras(HAND_PATH, width, height, wrist_profile,
                                    compare_workspace=compare_workspace_profile is not None)
        self.contact_log = None
        if record_contacts:
            from .contacts import ContactLog
            self.sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
            self.contact_log = ContactLog()
        self.sim.reset()
        # Publish PhysX link poses to USD so the eye-in-hand sensor follows the simulated wrist.
        self.sim.carb_settings.set_bool("/physics/updateToUsd", True)
        self.hand_index = self.robot.body_names.index("panda_hand")
        self.reset()
        aim_workspace(self.cameras["workspace"], eye, look)
        if compare_workspace_profile is not None:
            aim_workspace(self.cameras["comparison"], *WORKSPACE_MOUNTS[compare_workspace_profile])

    def reset(self):
        joints = self.robot.data.default_joint_pos.clone()
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
        self.robot.set_joint_position_target(joints)
        self.robot.reset()
        payload_state = self.payload.data.default_root_state.clone()
        self.payload.write_root_pose_to_sim(payload_state[:, :7])
        self.payload.write_root_velocity_to_sim(payload_state[:, 7:])
        self.payload.reset()
        self.sim.physics_sim_view.update_articulations_kinematic()
        self.robot.update(0.0)
        self.step_index = 0

    def step(self, joint_targets, *, render=True):
        """Advance one 30 Hz control tick. The robot and workpiece advance together."""
        self.robot.set_joint_position_target(joint_targets)
        self.robot.write_data_to_sim()
        self.contact_substeps = []
        self.finger_contact_substeps = []
        self.finger_opposition_substeps = []
        for _ in range(CONTROL_DECIMATION):
            self.sim.step(render=False)
            if self.contact_log:
                self.contact_substeps.append(self.contact_log.mask())
                if self.contact_log.record_fingers:
                    self.finger_contact_substeps.append(self.contact_log.finger_mask())
            self.robot.update(PHYSICS_DT)
            self.payload.update(PHYSICS_DT)
            if self.contact_log and self.contact_log.record_contact_points:
                center = self.payload.data.root_pos_w[0].tolist()
                self.finger_opposition_substeps.append(self.contact_log.contact_opposition(center))
        self.step_index += 1
        if render:
            self.sim.render()

    def observe(self):
        """Both camera frames and proprioception at the same paused physics tick."""
        self.sim.render()
        for sensor in self.cameras.values():
            sensor.update(PHYSICS_DT * CONTROL_DECIMATION, force_recompute=True)
        return {"step": self.step_index, "rgb": read_rgb(self.cameras),
                "joint_positions": self.robot.data.joint_pos[0].detach().cpu().tolist()}


class CarryScene(PandaTabletopScene):
    """Original cube-over-divider task."""

    def __init__(self, width=640, height=480, *, cube_offset_xy=(0.0, 0.0),
                 pad_offset_xy=(0.0, 0.0), wall_height=DIVIDER_SIZE[2], record_contacts=False,
                 wrist_profile=DEFAULT_WRIST, workspace_profile="front_oblique", compare_workspace_profile=None):
        self.pad_center = (PAD_CENTER[0] + pad_offset_xy[0], PAD_CENTER[1] + pad_offset_xy[1], PAD_CENTER[2])
        self.divider_center = (*DIVIDER_CENTER[:2], wall_height / 2)
        self.divider_size = (*DIVIDER_SIZE[:2], wall_height)
        self.cube_offset_xy = cube_offset_xy
        super().__init__(width, height, wrist_profile=wrist_profile, workspace_profile=workspace_profile,
                         record_contacts=record_contacts, compare_workspace_profile=compare_workspace_profile)
        self.cube = self.payload

    def _spawn_fixture(self):
        fixed_box("/World/Divider", self.divider_size, self.divider_center, (0.17, 0.32, 0.46))
        fixed_box("/World/TargetPad", PAD_SIZE, self.pad_center, (0.12, 0.54, 0.43))
        mark_goal_square(self.pad_center)

    def _spawn_payload(self):
        return RigidObject(RigidObjectCfg(
            prim_path="/World/Cube",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(CUBE_START[0] + self.cube_offset_xy[0], CUBE_START[1] + self.cube_offset_xy[1], CUBE_START[2]),
            ),
            spawn=sim_utils.CuboidCfg(
                size=(CUBE_SIDE,) * 3,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.07),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.75, dynamic_friction=0.60),
                visual_material=material((0.90, 0.22, 0.065)),
            ),
        ))
