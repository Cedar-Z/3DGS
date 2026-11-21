"""Episode-level Gaussian/MuJoCo expert demonstrations.

Teacher uses privileged map/pose ONLY to produce labels. Actor observations are
RGB-D history plus goal pixels, shared with deployment. Failed episodes remain
in the dataset and are reported; there is no success-based sample filtering.
"""
import argparse
from collections import deque
from types import SimpleNamespace
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from ..configuration import load_config
from ..control import make_controller
from ..rgbd import frontal_obstacle
from .scene import Scene, perturb
from .guide import VisualGuide, relative_path
from .expert import MPCExpert
from .model import WIDTH, HEIGHT, pack_rgbd
from .quadruped import Go2Plant

DATA_FORMAT = 'go2-gsnav-episodes-v2'
COLLECTOR_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def collect(config, output, *, episodes, seed, split='train'):
    output = Path(output)
    if (output/'manifest.json').exists(): raise ValueError('collection already exists; select a new output')
    output.mkdir(parents=True, exist_ok=True)
    scene = Scene(config); tasks = scene.tasks(seed, episodes)
    expert = MPCExpert(scene.map, config['robot'], config['gsnav']['expert'])
    guide = VisualGuide(scene.map, config)
    plant=Go2Plant(scene.map,tasks[0]['start'])
    dt = 1./config['rates']['sensor_hz']; control_dt = 1./config['rates']['control_hz']
    stopping_radius = config['local_policy'].get('stopping_radius_m',config['robot']['goal_radius_m'])
    identity=dict(seed=seed,episodes=episodes,split=split,source_sha256=scene.manifest['source_sha256'],
        camera=config['camera'],robot=config['robot'],options=config['gsnav'],collector_sha256=COLLECTOR_SHA)
    identity_file=output/'collection.json'
    if identity_file.exists():
        if json.loads(identity_file.read_text())!=identity:raise ValueError('partial collection configuration/source changed; choose a new output')
    else:
        if (output/'progress.json').exists():raise ValueError('legacy partial collection; select a new output')
        identity_file.write_text(json.dumps(identity,indent=2))
    started = time.perf_counter()
    reports=json.loads((output/'progress.json').read_text()) if (output/'progress.json').exists() else []
    total=sum(entry['frames'] for entry in reports)
    for episode in range(len(reports),len(tasks)):
        task=tasks[episode]
        rng=np.random.default_rng(np.random.SeedSequence([seed,episode,31]))
        plant.initialise(task['start'])
        guide.reset(); controller = make_controller(config['robot'])
        final_xy = np.array(task['goal'][:2]); rgb, depth, goals, labels = [], [], [], []
        goal_images, goal_images_alt = [], []; metadata = []; distributions=[]; teacher_valid=[]
        debug_poses=[]; debug_subgoals=[]; last_progress=0.; progress_origin=plant.xyyaw[:2].copy()
        goal_index = -1; success = False; failure_reason='time_limit'
        gain = rng.uniform(*config['gsnav']['sim2real']['velocity_gain_range'], 2)
        delay = int(rng.integers(config['gsnav']['sim2real']['action_delay_steps']+1))
        pending = deque([np.zeros(2) for _ in range(delay)])
        for step in range(round(config['gsnav']['sampling']['episode_limit_s']/dt)):
            current = plant.xyyaw
            debug_poses.append(current.tolist())
            try:changed=guide.update(current[:2],final_xy)
            except ValueError as error:failure_reason='navigation_domain: '+str(error);break
            if changed:
                jitter = config['gsnav']['sampling']['goal_yaw_jitter_rad']
                pictures = [scene.render([*guide.target, guide.heading+offset]).rgb for offset in (0., jitter)]
                goal_images.append(cv2.resize(pictures[0], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))
                goal_images_alt.append(cv2.resize(pictures[1], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))
                goal_index += 1
            debug_subgoals.append(guide.target.tolist())
            # Capture the live optical pose, including bob and tilt of the Go2.
            view = scene.renderer.render(plant.transform @ scene.mount, scene.K, *scene.size)
            color, distance, valid = perturb(view.rgb, view.depth_m, view.alpha > .7, rng, config['gsnav']['sim2real'])
            packed_rgb, packed_depth = pack_rgbd(color, distance, valid)
            blocked=frontal_obstacle(SimpleNamespace(depth_m=distance,valid=valid,K=scene.K,T_base_camera=scene.mount),
                                      maximum_speed_m_s=config['robot']['maximum_speed'])
            command,mode,distribution,label_valid=expert.label(current,guide.target,forward_allowed=not blocked,return_distribution=True)
            try:route=guide.planner.path(current[:2],guide.target)
            except ValueError as error:failure_reason='navigation_domain: '+str(error);break
            path = relative_path(route, current, config['gsnav']['model']['horizon'])
            geodesic = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
            rgb.append(packed_rgb); depth.append(packed_depth); goals.append(goal_index)
            labels.append((mode, float(command[1]/config['robot']['maximum_turn']), geodesic))
            metadata.append((path, float(valid.mean())))
            distributions.append(distribution);teacher_valid.append(label_valid)
            reference = np.zeros(2) if command[0]>0 and blocked else command
            # Matched 30Hz v14 actuator law; not direct teleportation/pose control.
            for tick in range(round(dt/control_dt)):
                stamp = (step*round(dt/control_dt)+tick)*control_dt
                action = controller.preview(reference, stamp); controller.commit(action, stamp)
                pending.append(action*gain)
                plant.step(pending.popleft(), control_dt)
            if np.linalg.norm(plant.xyyaw[:2]-final_xy) < stopping_radius:
                success = True;failure_reason=None;break
            if plant.contact or plant.fallen:failure_reason='contact_or_fall';break
            if np.linalg.norm(plant.xyyaw[:2]-progress_origin) > config['map'].get('progress_distance_m', .10):
                last_progress=step*dt; progress_origin=plant.xyyaw[:2].copy()
            if step*dt-last_progress > config['gsnav']['sampling'].get('stagnation_timeout_s', 12.):
                failure_reason='no_progress';break
        if not rgb:raise ValueError('sampler produced an invalid initial state: '+str(failure_reason))
        arrays = dict(rgb=np.asarray(rgb, np.uint8), depth_mm=np.asarray(depth, np.uint16),
            goal_rgb=np.asarray(goal_images, np.uint8), goal_alt_rgb=np.asarray(goal_images_alt, np.uint8),
            goal_index=np.asarray(goals, np.int32), mode=np.asarray([x[0] for x in labels], np.int64),
            yaw=np.asarray([x[1] for x in labels], np.float32), distance=np.asarray([x[2] for x in labels], np.float32),
            waypoints=np.asarray([x[0] for x in metadata], np.float32),
            confidence=np.asarray([x[1] for x in metadata], np.float32))
        arrays['action_distribution']=np.asarray(distributions,np.float32)
        arrays['teacher_valid']=np.asarray(teacher_valid,bool)
        arrays['debug_poses_not_actor_input']=np.asarray(debug_poses[:len(rgb)],np.float32)
        arrays['debug_subgoals_not_actor_input']=np.asarray(debug_subgoals[:len(rgb)],np.float32)
        # Terminal examples teach the stop mode as an image-conditioned outcome.
        # Their label is generated from known render geometry, not a hand-coded
        # inference angle rule. They remain in the same episode/split.
        terminal = scene.render([*guide.target, guide.heading])
        arrays['terminal_rgb'], arrays['terminal_depth_mm'] = pack_rgbd(terminal.rgb, terminal.depth_m, terminal.alpha > .7)
        file = f'episode_{episode:05d}.npz'; np.savez_compressed(output/file, **arrays)
        total += len(rgb)
        report = dict(file=file, task=task, frames=len(rgb), goals=len(goal_images),
                      sha256=hashlib.sha256((output/file).read_bytes()).hexdigest(),
                      expert_reached=success, contact=plant.contact,
                      failure_reason=failure_reason,
                      response_gain=gain.tolist(), command_delay_control_steps=delay)
        reports.append(report)
        print(json.dumps(dict(episode=episode+1, episodes=episodes, frames=total,
                              reached=success, contact=plant.contact, wall_s=round(time.perf_counter()-started, 1))), flush=True)
        # Progress survives interrupted collection; completed episode files are
        # independent shards and do not require loading the whole dataset.
        temporary=output/'progress.tmp';temporary.write_text(json.dumps(reports,indent=2));temporary.replace(output/'progress.json')
    manifest = dict(format=DATA_FORMAT, split=split, seed=seed,
        source_sha256=scene.manifest['source_sha256'], camera=config['camera'], robot=config['robot'],
        map_frame=scene.manifest['map_frame'], articulated_gait_simulated=True,
        model_spec=config['gsnav']['model'], teacher='offline_collision_aware_MPC',
        action_codebook=(expert.actions/[config['robot']['maximum_speed'],config['robot']['maximum_turn']]).tolist(),
        coordinate_labels='body_relative_route_only_no_absolute_xy',
        image_size=[WIDTH, HEIGHT], sensor_render_size=list(scene.size),
        frames=total, episodes=reports,
        Gaussian_multiview_equivalence=True, confidence_source='Gaussian_alpha_and_valid_depth',
        goal_yaw_offsets_rad=[0.,config['gsnav']['sampling']['goal_yaw_jitter_rad']],
        depth_safety_guard=True,
        collector_source_sha256=COLLECTOR_SHA,rng='independent_seed_sequence_per_episode',
        sim2real=config['gsnav']['sim2real'], wall_s=time.perf_counter()-started)
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]/'config/baseline.json')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--episodes', type=int, default=40)
    p.add_argument('--seed', type=int); p.add_argument('--split', choices=['train', 'validation'], default='train')
    args = p.parse_args(argv); config = load_config(args.config)
    cv2.setNumThreads(1)
    if args.episodes < 1: p.error('positive episode count required')
    seed_key = 'training_seed' if args.split == 'train' else args.split+'_seed'
    seed = args.seed if args.seed is not None else config['gsnav']['sampling'][seed_key]
    result = collect(config, args.output, episodes=args.episodes, seed=seed, split=args.split)
    print(json.dumps(dict(complete=True, frames=result['frames'], output=str(args.output))), flush=True)


if __name__ == '__main__': main()
