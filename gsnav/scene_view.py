"""Composite the simulated Go2 into a third-person view of the scanned scene."""
import mujoco
import numpy as np

from ..map import GaussianMap
from ..rendering import GaussianRenderer, HeightSlice


class SceneView:
    def __init__(self, session, width=640, height=416):
        self.plant = session.plant
        self.scan = session.scene.renderer
        self.scan_path = session.config["map"]["ply"]
        self.cutaway = None
        self.width, self.height = width, height
        self.renderer = mujoco.Renderer(self.plant.model, width=width, height=height)
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 3.8, 135, -60
        self.options = mujoco.MjvOption()
        # Group 2 is the visual mesh in the Go2 MJCF. Hide all physics geoms
        # from this camera without touching their simulation state.
        self.options.geomgroup[:] = 0
        self.options.geomgroup[2] = 1

    def render(self, *, show_ceiling=False):
        scan = self.scan
        if not show_ceiling:
            if self.cutaway is None:
                sliced = HeightSlice(GaussianMap(self.scan_path), scan.frame, max_height=1.55)
                self.cutaway = GaussianRenderer(sliced, scan.frame)
            scan = self.cutaway

        self.camera.lookat[:] = self.plant.data.xpos[self.plant.base_id]
        self.renderer.update_scene(self.plant.data, camera=self.camera, scene_option=self.options)
        # Use the exact pose and projection of the MuJoCo render for 3DGS too.
        camera = mujoco.mjv_averageCamera(*self.renderer.scene.camera)
        camera_pose = np.eye(4)
        right = np.cross(camera.forward, camera.up)
        camera_pose[:3, :3] = np.column_stack((right, -camera.up, camera.forward))
        camera_pose[:3, 3] = camera.pos
        vertical = camera.frustum_top - camera.frustum_bottom
        focal = self.height * camera.frustum_near / vertical
        intrinsics = np.array([[focal, 0., self.width / 2],
                               [0., focal, self.height * camera.frustum_top / vertical],
                               [0., 0., 1.]])
        background = scan.render(camera_pose, intrinsics, self.width, self.height)

        robot = self.renderer.render()
        self.renderer.enable_depth_rendering()
        try:
            robot_depth = self.renderer.render()
        finally:
            self.renderer.disable_depth_rendering()
        visible = robot_depth < .99 * camera.frustum_far
        # Expected depth from the scan is a soft surface estimate. Use it for
        # occlusion only where coverage is strong, with some tolerance at edges.
        occluded = (background.alpha > .85) & (background.depth_m + .05 < robot_depth)
        visible &= ~occluded
        image = background.rgb
        image[visible] = robot[visible]
        return image

    def close(self):
        self.renderer.close()
