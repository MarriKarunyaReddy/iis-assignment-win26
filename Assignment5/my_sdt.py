#!/usr/bin/env python3
"""Minimal Semantic Digital Twin: approach, grasp, lift, and save RGB-D panels."""
import os
import sys
import time
from pathlib import Path

GUI = "--gui" in sys.argv
if not GUI and sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.adapters.multi_sim import MujocoSim, MujocoActuator, MujocoCamera
from semantic_digital_twin.world_description.world_entity import Body, PositionServo, VelocityServo
from semantic_digital_twin.world_description.connection_properties import ServoGains, VelocityServoGains
from semantic_digital_twin.world_description.connections import Connection6DoF, FixedConnection
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.geometry import Box, Cylinder, Scale

try:
    from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional as Transform
except ImportError:
    from semantic_digital_twin.adapters.multi_sim import HomogeneousTransformationMatrix as Transform

try:
    from krrood_image.color import Color
    rgb_color = Color.from_red_green_blue
except ImportError:
    from semantic_digital_twin.world_description.geometry import Color
    rgb_color = Color.from_rgba

try:
    from semantic_digital_twin.world_description.shape_collection import ShapeCollection
except ImportError:
    from semantic_digital_twin.world_description.world_entity import ShapeCollection

HERE = Path(__file__).resolve().parent
URDF = HERE / "urdf" / "new_root.urdf"
OUT = HERE / "images"
CAM_NAME = "camera_link_rgbd"

TABLE_H = 0.75
MILK_SIZE = (0.07, 0.07, 0.195)
CUP_D, CUP_H = 0.08, 0.10
MILK_POS = (0.65, -0.15, TABLE_H + MILK_SIZE[2] / 2)
CUP_POS = (0.65, 0.15, TABLE_H + CUP_H / 2)

# Task 4: Actuator specs keyed by URDF joint names
ACTUATOR_SPECS = {
    "base_x_joint":       ("velocity", None, 250.0, 150.0),
    "base_y_joint":       ("velocity", None, 250.0, 150.0),
    "base_yaw_joint":     ("velocity", None, 40.0, 60.0),
    "lift_joint":         ("position", 3500.0, 350.0, 200.0),
    "reach_joint":        ("position", 1200.0, 120.0, 120.0),
    "left_finger_joint":  ("position", 1500.0, 60.0, 30.0),
    "right_finger_joint": ("position", 1500.0, 60.0, 30.0),
}

START = {
    "base_x_joint": -0.25,
    "base_y_joint": -0.15,
    "lift_joint": MILK_POS[2] - 0.24,
    "reach_joint": 0.05,
    "left_finger_joint": 0.055,
    "right_finger_joint": 0.055,
}


def build_world():
    world = URDFParser(urdf=URDF.read_text()).create_world()

    def add_fixed(name, size, rgb, xyz):
        shapes = ShapeCollection(shapes=[Box(scale=Scale(x=size[0], y=size[1], z=size[2]), color=rgb_color(red=rgb[0], green=rgb[1], blue=rgb[2]))])
        body = Body(name=PrefixedName(name=name, prefix="env"), visual=shapes, collision=shapes)
        world.add_connection(connection=FixedConnection(
            parent=world.root, child=body,
            parent_T_connection_expression=Transform.from_xyz_rpy(x=xyz[0], y=xyz[1], z=xyz[2])))

    def add_movable(name, shape):
        shapes = ShapeCollection(shapes=[shape])
        body = Body(name=PrefixedName(name=name, prefix="env"), visual=shapes, collision=shapes)
        conn = Connection6DoF.create_with_dofs(parent=world.root, child=body, world=world)
        world.add_connection(connection=conn)
        return conn

    with world.modify_world():
        add_fixed("floor", (6.0, 6.0, 0.02), (0.6, 0.6, 0.55), (0, 0, -0.01))
        add_fixed("table_top", (0.55, 1.0, 0.04), (0.62, 0.42, 0.25), (0.75, 0, TABLE_H - 0.02))
        milk = add_movable("milk_box", Box(scale=Scale(x=MILK_SIZE[0], y=MILK_SIZE[1], z=MILK_SIZE[2]), color=rgb_color(red=0.9, green=0.1, blue=0.1)))
        cup = add_movable("blue_cup", Cylinder(width=CUP_D, height=CUP_H, color=rgb_color(red=0.1, green=0.25, blue=0.95)))

        dofs = {d.name.name: d for d in world.degrees_of_freedom}
        for joint, (kind, k, d, limit) in ACTUATOR_SPECS.items():
            name = PrefixedName(name=f"{joint}_servo", prefix="bot")
            dof = dofs[joint]
            if kind == "velocity":
                gains = VelocityServoGains(damping=d, torque_limit=limit)
                try:
                    servo = VelocityServo(name=name, gains=gains, dofs=[dof])
                except TypeError:
                    servo = VelocityServo(name=name, gains=gains)
                    servo.add_dof(dof=dof)
                mj_act = MujocoActuator.create_velocity_servo(servo=servo)
            else:
                gains = ServoGains(stiffness=k, damping=d, torque_limit=limit)
                try:
                    servo = PositionServo(name=name, gains=gains, dofs=[dof])
                except TypeError:
                    servo = PositionServo(name=name, gains=gains)
                    servo.add_dof(dof=dof)
                mj_act = MujocoActuator.create_servo(servo=servo)
            servo.simulator_additional_properties.append(mj_act)
            world.add_actuator(actuator=servo)

        # Task 3: attach RGB-D camera
        cam_body = world.get_body_by_name(name="camera_link")
        cam_body.simulator_additional_properties.append(
            MujocoCamera(name=CAM_NAME, body=cam_body, fovy=58.0, resolution=[640.0, 480.0]))

    for conn, pos in ((milk, MILK_POS), (cup, CUP_POS)):
        for axis, val in zip((conn.x, conn.y, conn.z), pos):
            world.state[axis.id].position = val

    dofs = {d.name.name: d for d in world.degrees_of_freedom}
    for j, v in START.items():
        world.state[dofs[j].id].position = v
    world.notify_state_change()
    return world


class Controller:
    def __init__(self, sim):
        self.model = sim.simulator._mj_model
        self.data = sim.simulator._mj_data
        self.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        self.model.opt.impratio = 10.0
        self.model.vis.headlight.ambient[:] = 0.45
        self.model.vis.headlight.diffuse[:] = 0.6
        self.act = {self.model.joint(int(self.model.actuator_trnid[i, 0])).name: i
                    for i in range(self.model.nu)}

    def q(self, j):
        return float(self.data.joint(j).qpos[0])

    def set(self, j, v):
        self.data.ctrl[self.act[j]] = v

    def wait(self, sec):
        end = self.data.time + sec
        while self.data.time < end:
            time.sleep(0.005)

    def ramp(self, j, target, sec=2.0):
        start = float(self.data.ctrl[self.act[j]])
        for i in range(1, 51):
            self.set(j, start + (target - start) * i / 50)
            self.wait(sec / 50)

    def drive_to(self, j, target, speed=0.2):
        while abs(target - self.q(j)) > 0.004:
            self.set(j, float(np.clip(2.0 * (target - self.q(j)), -speed, speed)))
            self.wait(0.02)
        self.set(j, 0.0)

    def body_pos(self, name):
        for i in range(self.model.nbody):
            if self.model.body(i).name.endswith(name):
                return self.data.xpos[i].copy()
        raise KeyError(name)

    def save_rgbd(self, phase):
        OUT.mkdir(exist_ok=True)
        renderer = mujoco.Renderer(self.model, height=480, width=640)
        try:
            renderer.update_scene(self.data, camera=CAM_NAME)
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            renderer.update_scene(self.data, camera=CAM_NAME)
            depth = renderer.render().copy()
        finally:
            renderer.close()

        plt.imsave(OUT / f"{phase}_rgb.png", rgb)
        np.save(OUT / f"{phase}_depth.npy", depth)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        axes[0].imshow(rgb); axes[0].set_title(f"{phase}: RGB"); axes[0].axis("off")
        im = axes[1].imshow(np.clip(depth, 0, 3), cmap="plasma"); axes[1].set_title(f"{phase}: Depth [m]"); axes[1].axis("off")
        fig.colorbar(im, ax=axes[1], fraction=0.04)
        fig.tight_layout()
        fig.savefig(OUT / f"{phase}_panel.png", dpi=110)
        plt.close(fig)
        print(f"[{phase}] milk at {np.round(self.body_pos('milk_box'), 3)}, saved RGB-D")


def main():
    sim = MujocoSim(world=build_world(), headless=not GUI)
    sim.start_simulation()
    try:
        ctrl = Controller(sim)
        while ctrl.data.time == 0.0:
            time.sleep(0.001)
        for j, v in START.items():
            if not j.startswith("base"):
                ctrl.set(j, v)
        ctrl.wait(1.5)

        if GUI:
            for phase in ("approach", "grasp", "lift"):
                input(f"[{phase}] Move with MuJoCo sliders, then press ENTER to capture ")
                ctrl.save_rgbd(phase)
            return

        # Task 5 & 6: approach -> grasp -> lift
        ctrl.drive_to("base_x_joint", -0.05)
        ctrl.wait(0.8)
        ctrl.save_rgbd("approach")

        # Bring fingers cleanly around the milk box
        ctrl.ramp("reach_joint", 0.21, 2.0)
        ctrl.ramp("left_finger_joint", 0.015, 1.0)
        ctrl.ramp("right_finger_joint", 0.015, 1.0)
        ctrl.wait(0.8)
        ctrl.save_rgbd("grasp")

        z0 = ctrl.body_pos("milk_box")[2]
        ctrl.ramp("lift_joint", START["lift_joint"] + 0.16, 2.5)
        ctrl.wait(1.0)
        ctrl.save_rgbd("lift")

        rise = ctrl.body_pos("milk_box")[2] - z0
        print(f"Lift rise: {rise:.3f} m -> {'SUCCESS' if rise > 0.08 else 'FAILED'}")
    finally:
        sim.stop_simulation()


if __name__ == "__main__":
    main()
