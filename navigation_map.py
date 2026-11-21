"""Static Go2 traversability derived from Gaussian surface supports."""
from dataclasses import dataclass,asdict
import heapq
import json
import math
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation
from .map import GaussianMap,MapFrame


def merged_rectangles(mask):
    """Cover an obstacle raster with disjoint, half-open grid rectangles."""
    active = {}
    rectangles = []
    for x, row in enumerate(mask):
        padded = np.r_[False, row, False].astype(int)
        edges = np.flatnonzero(np.diff(padded))
        current = {}
        for run in zip(edges[::2], edges[1::2]):
            current[run] = active.pop(run, x)
        for (lo, hi), start in active.items():
            rectangles.append((start, x, lo, hi))
        active = current
    for (lo, hi), start in active.items():
        rectangles.append((start, len(mask), lo, hi))
    return rectangles


@dataclass(frozen=True)
class MapConfig:
    resolution_m:float=.10
    robot_radius_m:float=.43
    margin_m:float=.05
    obstacle_bottom_m:float=.12
    obstacle_top_m:float=.65
    opacity_min:float=.04
    maximum_gaussian_scale_m:float=.5
    obstacle_method:str='covariance'
    obstacle_minimum_samples:int=1
    floor_opacity_min:float|None=None
    floor_maximum_gaussian_scale_m:float|None=None
    floor_height_tolerance_m:float=.12
    floor_normal_z_min:float=.8
    floor_maximum_vertical_sigma_m:float|None=None
    floor_gap_radius_m:float|None=None

    def __post_init__(self):
        if self.obstacle_method not in ('covariance', 'supported_centers', 'coherent_centers'):
            raise ValueError('unknown Gaussian obstacle extraction method')
        if self.obstacle_minimum_samples < 1:
            raise ValueError('obstacle support requires a positive sample count')


class NavigationMap:
    def __init__(self,floor,obstacles,origin,config=MapConfig()):
        self.floor=np.asarray(floor,bool)
        self.obstacles=np.asarray(obstacles,bool)
        self.origin=np.asarray(origin,float)
        self.config=config
        # Unknown space is not free. Inflation is a robot size parameter,
        # independent of the scene or image matching thresholds.
        self.clearance=ndimage.distance_transform_edt(~self.obstacles)*config.resolution_m
        floor_clearance=ndimage.distance_transform_edt(self.floor)*config.resolution_m
        self.free=self.floor & (self.clearance>config.robot_radius_m+config.margin_m) & (floor_clearance>config.robot_radius_m)

    def cells(self,xy):return np.floor((np.asarray(xy)-self.origin)/self.config.resolution_m).astype(int)
    def world(self,ij):return self.origin+(np.asarray(ij)+.5)*self.config.resolution_m
    def in_bounds(self,ij):return bool(np.all(np.asarray(ij)>=0) and np.all(np.asarray(ij)<self.free.shape))
    def is_free(self,xy):
        c=self.cells(xy)
        return self.in_bounds(c) and bool(self.free[tuple(c)])

    def nearest(self,xy,tolerance=.5):
        if self.is_free(xy):return np.asarray(xy,float)
        good=np.argwhere(self.free)
        if not len(good):raise ValueError('map has no robot-clear floor')
        d=np.linalg.norm(self.world(good)-xy,axis=1);i=d.argmin()
        if d[i]>tolerance:raise ValueError(f'position is {d[i]:.2f} m from navigable floor')
        return self.world(good[i])

    def line_clear(self,a,b):
        points=np.linspace(a,b,max(2,int(np.linalg.norm(np.asarray(a)-b)/self.config.resolution_m*3)+1))
        ij=self.cells(points)
        return bool((ij>=0).all() and (ij<self.free.shape).all() and self.free[ij[:,0],ij[:,1]].all())

    def path(self,start,goal):
        start=self.nearest(start);goal=self.nearest(goal)
        s,t=tuple(self.cells(start)),tuple(self.cells(goal))
        queue=[(0.,0.,s)];cost={s:0.};parent={};found=False
        neighbours=[(a,b) for a in (-1,0,1) for b in (-1,0,1) if a or b]
        while queue:
            _,g,p=heapq.heappop(queue)
            if g>cost[p]+1e-8:continue
            if p==t:found=True;break
            for dx,dy in neighbours:
                q=(p[0]+dx,p[1]+dy)
                if not self.in_bounds(q) or not self.free[q]:continue
                if dx and dy and not (self.free[p[0]+dx,p[1]] and self.free[p[0],p[1]+dy]):continue
                step=math.hypot(dx,dy)*(1+.05/max(float(self.clearance[q]),.05))
                new=g+step
                if new<cost.get(q,float('inf')):
                    cost[q]=new;parent[q]=p
                    heapq.heappush(queue,(new+math.dist(q,t),new,q))
        if not found:raise ValueError('image goal is outside the reachable map component')
        cells=[t]
        while cells[-1]!=s:cells.append(parent[cells[-1]])
        points=np.vstack((start,self.world(np.asarray(cells[::-1])),goal))
        # Visibility simplification, with the SAME inflated free-space check.
        route=[points[0]];i=0
        while i<len(points)-1:
            j=len(points)-1
            while j>i+1 and not self.line_clear(points[i],points[j]):j-=1
            route.append(points[j]);i=j
        return np.asarray(route)

    def anchors(self,spacing=1.):
        components,n=ndimage.label(self.free)
        if not n:raise ValueError('no traversable connected component')
        count=np.bincount(components.ravel());count[0]=0
        mask=components==count.argmax()
        step=max(1,round(spacing/self.config.resolution_m))
        cells=[]
        for x in range(0,mask.shape[0],step):
            for y in range(0,mask.shape[1],step):
                chunk=np.argwhere(mask[x:x+step,y:y+step])
                if len(chunk):
                    center=np.array([x,y])+chunk
                    best=np.argmax(self.clearance[center[:,0],center[:,1]])
                    cells.append(center[best])
        return self.world(np.asarray(cells))

    def save(self,path):
        np.savez_compressed(path,floor=self.floor,obstacles=self.obstacles,origin=self.origin,
                            configuration=np.array(json.dumps(asdict(self.config))))
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as x:
            return cls(x['floor'],x['obstacles'],x['origin'],MapConfig(**json.loads(str(x['configuration']))))


def build_navigation_map(gaussians,frame,config=MapConfig()):
    xyz,q,s,a,_=gaussians.activated()
    xyz=frame.to_navigation(xyz);s=s*frame.scale_m
    largest=s.max(1)
    valid=np.isfinite(xyz).all(1)&np.isfinite(s).all(1)
    obstacle_samples=(a>config.opacity_min)&(largest<config.maximum_gaussian_scale_m)
    floor_opacity=config.opacity_min if config.floor_opacity_min is None else config.floor_opacity_min
    floor_scale=(config.maximum_gaussian_scale_m if config.floor_maximum_gaussian_scale_m is None
                 else config.floor_maximum_gaussian_scale_m)
    floor_samples=(a>floor_opacity)&(largest<floor_scale)&(abs(xyz[:,2])<config.floor_height_tolerance_m)
    valid &= obstacle_samples | floor_samples
    xyz,q,s=xyz[valid],q[valid],s[valid]
    obstacle_samples,floor_samples=obstacle_samples[valid],floor_samples[valid]
    rotations=np.einsum('ij,njk->nik',frame.rotation,Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix())
    normals=rotations[np.arange(len(q)),:,s.argmin(1)]
    floor_samples &= abs(normals[:,2])>config.floor_normal_z_min
    if config.floor_maximum_vertical_sigma_m is not None:
        vertical_sigma=np.linalg.norm(rotations[:,2,:]*s,axis=1)
        floor_samples &= vertical_sigma<config.floor_maximum_vertical_sigma_m
    floor_points=xyz[floor_samples]
    if len(floor_points)<100:raise ValueError('insufficient floor support; inspect map up axis/floor height/metric scale')
    low,high=np.quantile(floor_points[:,:2],[.001,.999],axis=0)
    origin=np.floor((low-.3)/config.resolution_m)*config.resolution_m
    shape=np.ceil((high+.3-origin)/config.resolution_m).astype(int)
    if shape.prod()>4000000:raise ValueError('navigation map extent is implausible; check units/outlier filtering')
    floor=np.zeros(shape,bool);obstacles=np.zeros(shape,bool)
    def raster(points):
        ids=np.floor((points[:,:2]-origin)/config.resolution_m).astype(int)
        ids=ids[((ids>=0)&(ids<shape)).all(1)]
        mask=np.zeros(shape,bool)
        if len(ids):mask[ids[:,0],ids[:,1]]=True
        return mask
    floor=raster(floor_points)
    if config.floor_gap_radius_m is None:
        floor=ndimage.binary_closing(floor,iterations=2)
    else:
        radius=round(config.floor_gap_radius_m/config.resolution_m)
        axis=np.arange(-radius,radius+1)
        disk=axis[:,None]**2+axis[None,:]**2<=radius**2
        floor=ndimage.binary_closing(floor,structure=disk)
    if config.obstacle_method in ('supported_centers','coherent_centers'):
        # Long, translucent splats are radiance support. Use compact, opaque
        # centers in the swept height band as evidence for obstacle cells.
        hit=obstacle_samples&(xyz[:,2]>=config.obstacle_bottom_m)&(xyz[:,2]<=config.obstacle_top_m)
        ids=np.floor((xyz[hit,:2]-origin)/config.resolution_m).astype(int)
        ids=ids[((ids>=0)&(ids<shape)).all(1)]
        support=np.bincount(np.ravel_multi_index(ids.T,shape),minlength=int(shape.prod())).reshape(tuple(shape))
        obstacles=support>=config.obstacle_minimum_samples
        if config.obstacle_method == 'coherent_centers':
            # Retain weak cells adjoining a supported obstacle without
            # turning surrounding empty cells into obstacles.
            obstacles=ndimage.binary_dilation(obstacles)&(support>0)
    else:
        sigma=np.sqrt(np.einsum('nij,nj->ni',rotations**2,s**2))
        hit=(obstacle_samples&(xyz[:,2]+2*sigma[:,2]>config.obstacle_bottom_m)
             &(xyz[:,2]-2*sigma[:,2]<config.obstacle_top_m)&(xyz[:,2]>.08))
        radii=np.ceil(np.maximum(sigma[hit,0],sigma[hit,1])/config.resolution_m).astype(int).clip(0,8)
        points=xyz[hit]
        for radius in np.unique(radii):
            layer=raster(points[radii==radius])
            if radius:layer=ndimage.maximum_filter(layer,size=2*int(radius)+1)
            obstacles |= layer
    nav=NavigationMap(floor,obstacles,origin,config)
    return nav,dict(foreground_gaussians=int(obstacle_samples.sum()),floor_gaussians=len(floor_points),
                    floor_cells=int(floor.sum()),obstacle_cells=int(obstacles.sum()),free_cells=int(nav.free.sum()),
                    origin=origin.tolist(),shape=shape.tolist())
