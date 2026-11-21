"""Unitree Go2 joint physics in the collision geometry of a Gaussian scene."""
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..navigation_map import merged_rectangles
from .locomotion import GO2_ASSETS, Go2VelocityController


class Go2Plant:
    """Compile the Go2 model with the navigation map's collision geometry."""

    def __init__(self, navigation, start):
        xml = ET.parse(GO2_ASSETS / "go2.xml").getroot()
        xml.set("model", "Go2 image navigation")
        xml.find("compiler").set("meshdir", str(GO2_ASSETS / "assets"))
        xml.find("option").attrib.update(timestep=".005", integrator="implicitfast", iterations="60")
        visual = ET.SubElement(xml, "visual")
        ET.SubElement(visual, "global", offwidth="1280", offheight="800")
        ET.SubElement(visual, "headlight", ambient=".4 .4 .4", diffuse=".7 .7 .7")
        asset = xml.find("asset")
        ET.SubElement(asset, "texture", name="floor_grid", type="2d", builtin="checker",
                      rgb1=".30 .34 .39", rgb2=".37 .41 .46", width="128", height="128")
        ET.SubElement(asset, "material", name="floor_surface", texture="floor_grid",
                      texrepeat="1 1", texuniform="true", reflectance="0")
        world = xml.find("worldbody")
        world.find("body[@name='base_link']/freejoint").set("name", "root")
        ET.SubElement(world, "geom", name="ground", type="plane", size="35 35 .1",
                      material="floor_surface", friction=".8 .02 .01", condim="3")
        cell = navigation.config.resolution_m
        for i, (x0, x1, y0, y1) in enumerate(merged_rectangles(navigation.obstacles)):
            x, y = navigation.origin + np.array([x0+x1, y0+y1]) * cell / 2
            ET.SubElement(world, "geom", name=f"map_obstacle_{i}", type="box",
                          pos=f"{x} {y} .4", size=f"{(x1-x0)*cell/2} {(y1-y0)*cell/2} .4",
                          rgba=".55 .62 .68 .36")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.base_id = self.model.body("base_link").id
        self.ground_id = self.model.geom("ground").id
        self.feet = {self.model.geom(name).id for name in ("FR", "FL", "RR", "RL")}
        self.obstacles = {i for i in range(self.model.ngeom)
                          if self.model.geom(i).name.startswith("map_obstacle_")}
        self.start = np.asarray(start, dtype=float)
        self.controller = Go2VelocityController(self.model)

    def initialise(self, start=None):
        if start is not None:
            self.start=np.asarray(start,dtype=float)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [*self.start[:2], .32]
        yaw = self.start[2]
        self.data.qpos[3:7] = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        self.data.qpos[self.controller.qpos_indices] = self.controller.default
        self.controller.reset()
        self.remainder = 0.
        self.contact = False
        self.fallen = False
        self.foot_contacts = 0
        mujoco.mj_forward(self.model, self.data)
        self.step([0., 0.], .6)

    @property
    def transform(self):
        result = np.eye(4)
        result[:3, :3] = self.data.xmat[self.base_id].reshape(3, 3)
        result[:3, 3] = self.data.xpos[self.base_id]
        return result

    @property
    def xyyaw(self):
        base = self.transform
        return np.r_[base[:2, 3], math.atan2(base[1, 0], base[0, 0])]

    @property
    def twist(self):
        world = self.data.qvel[:3]
        base = self.transform[:3, :3].T @ world
        return np.r_[base[:2], self.data.sensor("imu_gyro").data[2]]

    def step(self, command, duration):
        self.controller.set_command(*command)
        self.remainder += duration
        dt = self.model.opt.timestep
        while self.remainder + 1e-10 >= dt:
            self.controller.apply(self.data)
            mujoco.mj_step(self.model, self.data)
            self.remainder -= dt
            for contact in self.data.contact[:self.data.ncon]:
                a, b = contact.geom1, contact.geom2
                if a in self.obstacles or b in self.obstacles:
                    self.contact = True
                if (a == self.ground_id and b in self.feet) or (b == self.ground_id and a in self.feet):
                    self.foot_contacts += 1
            if self.data.xpos[self.base_id, 2] < .16 or self.data.xmat[self.base_id, 8] < .6:
                self.fallen = True
