"""Immutable Gaussian scene, reproducible task sampler and sensor randomization."""
import hashlib
from io import BytesIO
import json
import numpy as np
from PIL import Image
from scipy.ndimage import label
from ..configuration import load_prepared, verify_prepared, rig, intrinsics
from ..geometry import pose
from ..map import GaussianMap
from ..navigation_map import NavigationMap
from ..rendering import GaussianRenderer
from ..visual_route import ExternalRoutePlanner


def perturb_image(rgb):
    """Apply a small exposure change and JPEG compression to a goal photo."""
    image = np.clip(rgb.astype(float) * .93 + 4., 0, 255).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format='JPEG', quality=88)
    return np.asarray(Image.open(BytesIO(buffer.getvalue())).convert('RGB'))


class Scene:
    def __init__(self, config):
        self.config = config
        self.root, self.manifest, frame = load_prepared(config['prepared'])
        verify_prepared(config, self.manifest)
        self.map = NavigationMap.load(self.root/'navigation.npz')
        self.renderer = GaussianRenderer(GaussianMap(config['map']['ply']), frame)
        self.mount, self.K = rig(config), intrinsics(config)
        self.size = (config['camera']['width'], config['camera']['height'])
        self.planner = ExternalRoutePlanner(self.map)
        components, _ = label(self.map.free)
        sizes = np.bincount(components.ravel()); sizes[0] = 0
        self.cells = np.argwhere(components == sizes.argmax())

    def render(self, body_xyyaw):
        return self.renderer.render(pose(*body_xyyaw, z=self.config['camera']['body_height_m'])@self.mount,
                                    self.K, *self.size)

    def tasks(self, seed, count):
        rng = np.random.default_rng(seed); options = self.config['gsnav']['sampling']
        tasks = []; seen = set()
        for attempt in range(max(1000, count*100)):
            ids = rng.choice(len(self.cells), 2, replace=False)
            pair = tuple(int(i) for i in ids)
            if pair in seen: continue
            a, b = self.map.world(self.cells[ids])
            a = a+rng.uniform(-.02, .02, 2); b = b+rng.uniform(-.02, .02, 2)
            if np.linalg.norm(a-b) < options['minimum_route_m']: continue
            route = self.planner.path(a, b)
            length = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
            if not options['minimum_route_m'] <= length <= options['maximum_route_m']: continue
            start = [*a, rng.uniform(-np.pi, np.pi)]
            goal = [*b, rng.uniform(-np.pi, np.pi)]
            identity = hashlib.sha256(json.dumps([seed, start, goal]).encode()).hexdigest()[:16]
            tasks.append(dict(id=identity, start=start, goal=goal, geodesic_m=length, seed=seed))
            seen.add(pair)
            if len(tasks) == count: return tasks
        raise ValueError('not enough reachable pairs for configured distance range')


def perturb(rgb, depth, valid, rng, profile):
    color = rgb.astype(np.float32)/255.
    color *= rng.uniform(1-profile['rgb_gain'], 1+profile['rgb_gain'], (1, 1, 3))
    color += rng.normal(0, profile['rgb_noise'], color.shape)
    depth = depth+ rng.normal(0, profile['depth_noise_m'], depth.shape)
    valid = valid & (rng.random(valid.shape) >= profile['depth_dropout'])
    return (np.clip(color, 0, 1)*255).astype(np.uint8), np.where(valid, depth, 0.).astype(np.float32), valid
