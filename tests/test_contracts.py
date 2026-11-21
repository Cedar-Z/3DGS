import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
from PIL import Image
from go2_gs_image_nav.map import GaussianMap,MapFrame
from go2_gs_image_nav.geometry import pose,inverse,transform,xyzrpy
from go2_gs_image_nav.navigator import PoseTracker
from go2_gs_image_nav.control import RouteFollower,make_controller
from go2_gs_image_nav.goal import load_goal


class Contracts(unittest.TestCase):
    def test_map_rotation_and_scale_preserve_camera_projection_and_source_sh(self):
        f=MapFrame('y',2.,-1.7)
        self.assertAlmostEqual(np.linalg.det(f.rotation),1.)
        world=np.array([[1.,.5,3.],[2.,.2,4.]])
        T=pose(1.,2.,.2,z=.4)@xyzrpy([.26,0,.1,-np.pi/2,0,-np.pi/2])
        source_camera=f.camera_in_source(T)
        camera_source=transform(inverse(source_camera),world)
        camera_nav=transform(inverse(T),f.to_navigation(world))
        np.testing.assert_allclose(camera_nav,2*camera_source,atol=1e-10)
        self.assertAlmostEqual(f.to_navigation([[0.,-1.7,0.]])[0,2],0.)

    def test_plain_point_cloud_cannot_masquerade_as_gaussians(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'plain.ply'
            path.write_bytes(b'ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n'+np.zeros(3,'<f4').tobytes())
            with self.assertRaisesRegex(ValueError,'Gaussian parameters'):GaussianMap(path)

    def test_goal_loader_does_not_consume_supplied_pose_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'target.png';image=np.full((32,40,3),125,np.uint8);Image.fromarray(image).save(path)
            path.with_suffix('.camera.json').write_text(json.dumps(dict(width=40,height=32,K=np.eye(3).tolist(),
                map_pose=[999,999,999],target_xyz=[-999,-999,-999])))
            rgb,K=load_goal(path);np.testing.assert_array_equal(rgb,image);np.testing.assert_array_equal(K,np.eye(3))

    def test_delayed_visual_result_corrects_current_pose_without_rewinding_odometry(self):
        mount=xyzrpy([.26,0,.1,-np.pi/2,0,-np.pi/2]);tracker=PoseTracker(mount)
        tracker.predict(pose(0,0,0),'epoch')
        tracker.correct(SimpleNamespace(T_navigation_camera=pose(10,20,np.pi/2)@mount),pose(0,0,0),'epoch')
        tracker.predict(pose(1,0,0),'epoch')
        result=tracker.correct(SimpleNamespace(T_navigation_camera=pose(10,20.3,np.pi/2)@mount),pose(.3,0,0),'epoch')
        self.assertTrue(result);np.testing.assert_allclose(tracker.x,[10,21,np.pi/2],atol=1e-8)
        np.testing.assert_allclose(tracker.last_odometry,pose(1,0,0))
        tracker.predict(pose(0,0,0),'new_epoch');self.assertIsNone(tracker.x)
        self.assertFalse(tracker.correct(SimpleNamespace(T_navigation_camera=pose(10,20,np.pi/2)@mount),pose(0,0,0),'epoch'))

    def test_visual_measurement_really_corrects_odometry(self):
        mount=np.eye(4);tracker=PoseTracker(mount)
        tracker.predict(pose(0,0,0),'epoch');tracker.correct(SimpleNamespace(T_navigation_camera=pose(0,0,0)),pose(0,0,0),'epoch')
        tracker.predict(pose(.6,0,0),'epoch')
        self.assertTrue(tracker.correct(SimpleNamespace(T_navigation_camera=pose(.5,0,0)),pose(.6,0,0),'epoch'))
        self.assertTrue(.5<tracker.x[0]<.6)

    def test_shortest_signed_heading_and_position_only_arrival(self):
        route=np.array([[0.,0.],[-2.,-.08]])
        follower=RouteFollower(route)
        command=follower.reference([0,0,np.pi-.04])
        self.assertGreater(command[0],0.);self.assertLess(abs(command[1]),.2)
        command=follower.reference([-2.,-.08,0.]);np.testing.assert_array_equal(command,[0.,0.])
        self.assertTrue(follower.completed)

    def test_velocity_deadbands_and_hard_reset_are_preserved(self):
        controller=make_controller(dict(maximum_speed=.35,minimum_speed=.35,maximum_turn=1.,minimum_turn=.5))
        command=controller.preview([.35,0.],1.);self.assertEqual(command[0],.35)
        controller.commit(command,1.);controller.reset()
        turn=controller.preview([0.,.3],2.);self.assertGreaterEqual(abs(turn[1]),.5)


if __name__=='__main__':unittest.main()
