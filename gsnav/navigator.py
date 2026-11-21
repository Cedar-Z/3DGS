"""Combine external map guidance with a temporal visual policy."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import label
from ..navigator import ImageGoalNavigator
from .guide import VisualGuide
from .model import TemporalPolicy
from .selection import choose


class TemporalNavigator(ImageGoalNavigator):
    def __init__(self, config, scene_root, renderer):
        from ..configuration import rig, intrinsics
        super().__init__(scene_root, rig(config), config['robot'], {'backend': 'static'})
        self.config = config; self.renderer = renderer; self.K = intrinsics(config)
        if config['gsnav'].get('localization',{}).get('gaussian_atlas',False):
            from .atlas import GaussianAtlas,HybridDatabase
            options=config['gsnav']['localization']
            self.database=HybridDatabase(self.database,GaussianAtlas(scene_root,renderer,rig(config),config),
                refine_sparse=options.get('refine_sparse',False),refine_tracking=options.get('refine_tracking',False),
                tracking_candidates=options.get('tracking_candidates'),
                extended_refinement_candidates=options.get('extended_refinement_candidates'),
                refine_goal=options.get('refine_goal',False))
        self.guide = VisualGuide(self.map, config)
        self.components,_=label(self.map.free)
        self.policy = TemporalPolicy(config['local_policy']['checkpoint'], robot=config['robot'],
                                      camera=config['camera'], device=config['local_policy']['device'],
                                      inference=config['gsnav'].get('inference'))
        from ..geometry import pose
        cell=np.argwhere(self.map.free)[0];xy=self.map.world(cell);camera=config['camera']
        self.renderer.render(pose(*xy,0.,z=camera['body_height_m'])@rig(config),self.K,camera['width'],camera['height'])
        self.frame = None; self.subgoal_rgb = None
        self.route_action_prior=config['gsnav'].get('route_action_prior')
        self.turn_continuity=config['gsnav'].get('turn_continuity_log_weight',0.)
        self.stopping_radius=config['local_policy'].get('stopping_radius_m',self.robot['goal_radius_m'])
        self.last_key = None; self.last_command = np.zeros(2)

    def plan(self):
        if self.goal is None or self.tracker.x is None: raise ValueError('image goal / visual reference required')
        start=self.map.nearest(self.tracker.x[:2])
        component=self.components[tuple(self.map.cells(start))]
        cells=np.argwhere(self.components==component)
        points=self.map.world(cells)
        distances=np.linalg.norm(points-self.goal.image_position_xy,axis=1)
        nearest=int(np.argmin(distances))
        tolerance=self.config['gsnav']['localization'].get('maximum_goal_projection_m',.5)
        if distances[nearest]>tolerance:raise ValueError('goal image has no reachable floor projection in current component')
        if self.components[tuple(self.map.cells(self.goal.navigation_position_xy))]!=component:
            self.goal=replace(self.goal,navigation_position_xy=points[nearest])
        self.route = self.guide.planner.path(self.tracker.x[:2], self.goal.navigation_position_xy)
        self.guide.reset(); self.policy.reset(); self.last_key = None
        self.last_command = np.zeros(2)
        self.follower = SimpleNamespace(completed=False)
        return self.route

    def observe_rgbd(self, frame):
        from .camera import canonical_rgbd
        self.frame=frame
        self.actor_rgb,self.actor_depth=canonical_rgbd(frame.rgb,frame.depth_m,frame.valid,frame.K,self.K,
            (self.config['camera']['width'],self.config['camera']['height']))

    def reference(self):
        if self.frame is None or self.follower is None or self.tracker.x is None: return np.zeros(2)
        stopping_radius=getattr(self,'stopping_radius',self.robot['goal_radius_m'])
        if np.linalg.norm(self.tracker.x[:2]-self.goal.navigation_position_xy) <= stopping_radius:
            self.follower.completed = True
            return np.zeros(2)
        if self.last_key == self.frame.frame_id: return self.last_command.copy()
        changed = self.guide.update(self.tracker.x[:2], self.goal.navigation_position_xy)
        if changed:
            from ..geometry import pose
            camera = self.config['camera']
            self.subgoal_rgb = self.renderer.render(
                pose(*self.guide.target, self.guide.heading, z=camera['body_height_m'])@self.tracker.T_base_camera,
                self.K, camera['width'], camera['height']).rgb
        color=getattr(self,'actor_rgb',self.frame.rgb)
        depth=getattr(self,'actor_depth',np.where(self.frame.valid,self.frame.depth_m,0.))
        result = self.policy.predict(color, depth, self.subgoal_rgb)
        continuity = getattr(self,'turn_continuity',0.)
        previous_turn = self.last_command[1] if continuity else 0.
        self.last_command = result['velocity']; self.last_key = self.frame.frame_id
        prior=getattr(self,'route_action_prior',None)
        probabilities=result.get('action_probabilities')
        quantile=result.get('sampling_quantile')
        if prior is not None:
            from .guide import rank_actions
            probabilities=rank_actions(self.tracker.x,self.guide.target,
                result['candidate_velocities'],probabilities,**prior)
            quantile=None
        if prior is not None or continuity:
            # Penalize a sign flip when visual and route scores are close.
            velocities = result['candidate_velocities']
            if continuity and abs(previous_turn)>=.15:
                reverses = velocities[:,1]*previous_turn < -.15*abs(previous_turn)
                probabilities = probabilities*np.exp(-continuity*reverses)
            self.last_command = velocities[choose(probabilities,quantile)]
        return self.last_command.copy()
