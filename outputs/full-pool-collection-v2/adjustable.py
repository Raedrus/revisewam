"""Fixture A reset adapter. The frozen rack body, finish and skill code are reused."""
import math

import torch


def write_pose(asset, xyz, yaw=0., *, reset_velocity=True):
    state = [*xyz, math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]
    asset.write_root_pose_to_sim(torch.as_tensor([state], dtype=torch.float32, device=asset.device))
    if reset_velocity:
        asset.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=asset.device))
    asset.reset()


class AdjustableA:
    def __init__(self, scene, rigid_object, rigid_cfg, sim_utils, stage, geom):
        from sim.scene import material

        self.parts = {}
        self.cy = .115 if scene.side == "right" else -.115
        layout = {
            "LipPost": ((.017, .009, .024), .023, .019),
            "LipLedge": ((.017, .013, .004), .021, .033),
            **{f"Guide{end}{flank}": ((.015, .005, .011), y, .0125)
               for end in ("Far", "Near") for flank, y in (("L", -.0165), ("R", .0165))},
        }
        for name, (size, y, z) in layout.items():
            original = f"/World/Fixture/{name}"
            if not stage.RemovePrim(original):
                raise RuntimeError(f"Missing Fixture A prim {original}")
            path = f"/World/AdjustableA/{name}"
            x = .008 if name.startswith("Lip") else (-.035 if "Far" in name else .035)
            xyz = (.340 + x, self.cy + y, z)
            cfg = rigid_cfg(
                prim_path=path,
                spawn=sim_utils.CuboidCfg(size=size, visible=False,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
                    mass_props=sim_utils.MassPropertiesCfg(mass=.1)),
                init_state=rigid_cfg.InitialStateCfg(pos=xyz),
            )
            collider = rigid_object(cfg)
            visual = geom.Xform.Define(stage, f"/World/AdjustableAVisual/{name}").AddTranslateOp()
            color = (.71, .39, .09) if name.startswith("Lip") else (.40, .47, .52)
            appearance = sim_utils.CuboidCfg(size=size, visual_material=material(color))
            appearance.func(f"/World/AdjustableAVisual/{name}/Box", appearance)
            self.parts[name] = collider, visual, y, z

    def move(self, lip_mm, guide_mm):
        from pxr import Gf
        if lip_mm not in (-12, 8, 16, 24, 32) or guide_mm not in (24, 27, 30, 33, 35):
            raise ValueError("Only the adjustable Fixture A grid is authorized")
        for name, (collider, visual, y, z) in self.parts.items():
            x_mm = lip_mm if name.startswith("Lip") else (-guide_mm if "Far" in name else guide_mm)
            xyz = (.340 + x_mm / 1000, self.cy + y, z)
            write_pose(collider, xyz, reset_velocity=False)
            visual.Set(Gf.Vec3d(*xyz))
