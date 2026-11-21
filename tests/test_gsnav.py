"""Contracts for temporal pixel-only navigation and reproducible training."""
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from types import SimpleNamespace
import numpy as np
import torch
from go2_gs_image_nav.gsnav.model import TemporalActor,TemporalPolicy,FORMAT
from go2_gs_image_nav.gsnav.guide import relative_path
from go2_gs_image_nav.gsnav.train import Replay,main as train
from go2_gs_image_nav.gsnav.collect import DATA_FORMAT
from go2_gs_image_nav.gsnav.navigator import TemporalNavigator
from go2_gs_image_nav.configuration import load_config

ROOT=Path(__file__).resolve().parents[1]


def fixture(directory,split,task):
    directory.mkdir();rng=np.random.default_rng(4);n=8
    rgb=rng.integers(0,256,(n,72,96,3),dtype=np.uint8)
    np.savez_compressed(directory/'episode_00000.npz',rgb=rgb,depth_mm=np.full((n,72,96),1000,np.uint16),
        goal_rgb=rgb[:2],goal_alt_rgb=rgb[1:3],goal_index=np.arange(n)%2,
        mode=np.arange(n)%3,yaw=np.linspace(-1,1,n).astype(np.float32),
        waypoints=np.zeros((n,5,2),np.float32),distance=np.ones(n,np.float32),confidence=np.ones(n,np.float32),
        terminal_rgb=rgb[0],terminal_depth_mm=np.full((72,96),1000,np.uint16))
    config=load_config(ROOT/'config/baseline.json')
    manifest=dict(format=DATA_FORMAT,split=split,camera=config['camera'],robot=config['robot'],
        source_sha256='fixture',episodes=[dict(file='episode_00000.npz',task=dict(id=task))])
    (directory/'manifest.json').write_text(json.dumps(manifest))


class GSNavTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_temporal_actor_has_no_pose_head_and_uses_history_and_goal(self):
        self.assertEqual(list(inspect.signature(TemporalActor.forward).parameters),['self','rgbd_history','goal_rgb'])
        model=TemporalActor(dim=32,layers=1)
        self.assertFalse(any('pose' in key or 'origin' in key for key in model.state_dict()))
        x=torch.rand(2,4,4,72,96,requires_grad=True);g=torch.rand(2,3,72,96,requires_grad=True)
        out=model(x,g);(out['waypoints'].square().mean()+out['yaw'].square().mean()).backward()
        self.assertGreater(float(x.grad[:,:-1].abs().sum()),0.)
        self.assertGreater(float(x.grad[:,:,3].abs().sum()),0.)
        self.assertGreater(float(g.grad.abs().sum()),0.)

    def test_relative_labels_are_invariant_to_map_translation_and_rotation(self):
        route=np.array([[1.,2.],[2.,2.],[3.,3.]])
        current=np.array([1.,2.,.3]);a=relative_path(route,current)
        yaw=.9;c,s=np.cos(yaw),np.sin(yaw);R=np.array([[c,-s],[s,c]])
        moved=route@R.T+[100.,-70.];p=np.r_[current[:2]@R.T+[100.,-70.],current[2]+yaw]
        np.testing.assert_allclose(a,relative_path(moved,p),atol=1e-6)

    def test_checkpoint_allows_new_map_but_checks_camera_and_embodiment(self):
        config=load_config(ROOT/'config/baseline.json');model=TemporalActor(dim=32,layers=1)
        state=dict(format=FORMAT,model=model.state_dict(),model_spec=model.spec,camera=config['camera'],
            robot=config['robot'],step=7,source_maps=['only-training-provenance'])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.pt';torch.save(state,path)
            policy=TemporalPolicy(path,robot=config['robot'],camera=config['camera'],device='cpu')
            rgb=np.zeros((72,96,3),np.uint8);depth=np.ones((72,96),np.float32)
            out=policy.predict(rgb,depth,rgb)
            self.assertEqual(out['waypoints'].shape,(5,2));self.assertTrue(np.isfinite(out['velocity']).all())
            self.assertEqual(len(policy.history),4);policy.reset();self.assertEqual(len(policy.history),0)
            with self.assertRaisesRegex(ValueError,'differs'):
                TemporalPolicy(path,robot=dict(config['robot'],maximum_speed=.4),camera=config['camera'],device='cpu')

    def test_replay_preserves_episode_boundaries_and_split_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);fixture(folder/'train','train','a')
            replay=Replay([folder/'train'],'cpu',4,expected_split='train')
            np.testing.assert_array_equal(replay.history[0].numpy(),[0,0,0,0])
            np.testing.assert_array_equal(replay.history[-1].numpy(),[8,8,8,8])
            with self.assertRaisesRegex(ValueError,'split'):
                Replay([folder/'train'],'cpu',4,expected_split='validation')

    def test_training_resume_restores_optimizer_and_rejects_task_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);fixture(folder/'train','train','a');fixture(folder/'val','validation','b')
            config=load_config(ROOT/'config/baseline.json')
            config['gsnav']['model'].update(dim=32,layers=1)
            config['gsnav']['training']['validate_every']=1
            cfg=folder/'config.json';cfg.write_text(json.dumps(config))
            common=['--config',str(cfg),'--data',str(folder/'train'),'--validation',str(folder/'val'),
                '--output',str(folder/'weights'),'--device','cpu','--batch-size','2','--no-consistency']
            train(common+['--steps','1']);train(common+['--steps','2','--resume',str(folder/'weights/last.pt')])
            state=torch.load(folder/'weights/last.pt',weights_only=False)
            self.assertEqual(state['step'],2)
            self.assertEqual(float(next(iter(state['optimizer']['state'].values()))['step']),2.)
            manifest=json.loads((folder/'val/manifest.json').read_text());manifest['episodes'][0]['task']['id']='a'
            (folder/'val/manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'leakage'):
                train(common+['--steps','1','--output',str(folder/'leaky')])

    def test_deployment_action_comes_from_actor_with_no_expert_fallback(self):
        nav=TemporalNavigator.__new__(TemporalNavigator)
        nav.frame=SimpleNamespace(frame_id='x',rgb=np.zeros((72,96,3),np.uint8),
            depth_m=np.ones((72,96)),valid=np.ones((72,96),bool))
        nav.follower=SimpleNamespace(completed=False);nav.tracker=SimpleNamespace(x=np.zeros(3))
        nav.goal=SimpleNamespace(navigation_position_xy=np.array([5.,0.]))
        nav.robot=dict(goal_radius_m=.35);nav.last_key=None;nav.subgoal_rgb=nav.frame.rgb
        nav.guide=SimpleNamespace(update=lambda *_:False)
        nav.policy=SimpleNamespace(predict=Mock(return_value=dict(velocity=np.array([0.,-.75]),mode=1,
            waypoints=np.zeros((5,2)),mode_probabilities=np.array([0.,1.,0.]),distance=.8)))
        np.testing.assert_array_equal(nav.reference(),[0.,-.75]);nav.reference()
        nav.policy.predict.assert_called_once()

    def test_measured_camera_intrinsics_are_canonicalized_before_actor(self):
        from go2_gs_image_nav.gsnav.camera import canonical_rgbd
        from go2_gs_image_nav.geometry import camera_matrix
        y,x=np.mgrid[:240,:320];rgb=np.stack((x%256,y,np.zeros_like(x)),-1).astype(np.uint8)
        depth=np.full((240,320),2.,np.float32);valid=np.ones((240,320),bool)
        wide=camera_matrix(320,240,90);target=camera_matrix(320,240,69)
        color,distance=canonical_rgbd(rgb,depth,valid,wide,target,(320,240))
        np.testing.assert_allclose(distance,2.)
        self.assertEqual(color.shape,rgb.shape)
        with self.assertRaisesRegex(ValueError,'cover training FOV'):
            canonical_rgbd(rgb,depth,valid,target,wide,(320,240))

    def test_sparse_and_gaussian_association_share_the_upper_layer_only(self):
        from go2_gs_image_nav.gsnav.atlas import HybridDatabase
        sparse=Mock();sparse.localize.side_effect=ValueError('low texture')
        atlas=Mock();atlas.localize.return_value='photo-pose'
        db=HybridDatabase(sparse,atlas)
        self.assertEqual(db.localize(np.zeros((2,2,3)),np.eye(3)),'photo-pose')
        with self.assertRaises(ValueError):db.localize(np.zeros((2,2,3)),np.eye(3),prior=np.eye(4))
        atlas.localize.assert_called_once()

    def test_swept_body_filter_only_masks_collisions_and_preserves_neural_ranking(self):
        from go2_gs_image_nav.gsnav.safety import ActionShield
        from go2_gs_image_nav.navigation_map import NavigationMap
        config=load_config(ROOT/'config/baseline.json')
        floor=np.ones((80,60),bool);floor[[0,-1]]=False;floor[:,[0,-1]]=False
        obstacles=~floor.copy();obstacles[32:46,20:40]=True
        shield=ActionShield(NavigationMap(floor,obstacles,[-1.,-1.]),config['robot'],config['gsnav']['safety'])
        candidates=np.array([[.35,0.],[0.,.75],[0.,-.75]])
        command,report=shield.select([1.7,2.,0.],candidates,np.array([.9,.06,.04]))
        self.assertTrue(report['intervened']);np.testing.assert_array_equal(command,[0.,.75])
        command,_=shield.select([1.7,2.,0.],candidates,np.array([.9,.04,.06]))
        np.testing.assert_array_equal(command,[0.,-.75])
        command,report=shield.select([0.,0.,0.],candidates,np.array([.9,.06,.04]))
        self.assertFalse(report['intervened']);np.testing.assert_array_equal(command,[.35,0.])

    def test_soft_buffer_cannot_trap_an_otherwise_collision_free_body(self):
        from go2_gs_image_nav.gsnav.safety import ActionShield
        from go2_gs_image_nav.navigation_map import NavigationMap
        config=load_config(ROOT/'config/baseline.json')
        floor=np.ones((80,60),bool);floor[[0,-1]]=False;floor[:,[0,-1]]=False
        obstacles=~floor.copy();obstacles[32:46,20:40]=True
        shield=ActionShield(NavigationMap(floor,obstacles,[-1.,-1.]),config['robot'],config['gsnav']['safety'])
        candidates=np.array([[.35,0.],[0.,.5],[0.,-.5]])
        command,report=shield.select([1.79,2.,0.],candidates,np.array([.9,.06,.04]))
        self.assertEqual(report['constraint_margin_m'],0.)
        self.assertEqual(command[0],0.)
        self.assertTrue(shield.feasible([1.79,2.,0.],command[None],footprint=shield.body_footprint)[0])
        command,report=shield.select([2.0,2.,0.],candidates,np.array([.9,.06,.04]))
        self.assertEqual(report['feasible_actions'],0)
        np.testing.assert_array_equal(command,[0.,0.])

    def test_front_depth_blocks_forward_but_leaves_safe_turns(self):
        from go2_gs_image_nav.gsnav.safety import ActionShield
        from go2_gs_image_nav.navigation_map import NavigationMap
        config=load_config(ROOT/'config/baseline.json')
        floor=np.ones((60,60),bool)
        shield=ActionShield(NavigationMap(floor,np.zeros_like(floor),[-3.,-3.]),
                            config['robot'],config['gsnav']['safety'])
        actions=np.array([[.35,0.],[0.,.75],[0.,-.75]])
        command,report=shield.select([0.,0.,0.],actions,np.array([.9,.07,.03]),forward_blocked=True)
        self.assertEqual(report['feasible_actions'],2)
        np.testing.assert_array_equal(command,[0.,.75])

if __name__=='__main__':unittest.main()
