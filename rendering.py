"""Native gsplat anisotropic alpha compositing; RGB and expected-depth output."""
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import numpy as np
import torch
from .geometry import inverse


@lru_cache(maxsize=1)
def load_rasterization():
    """Load the pinned gsplat extension once, serializing cold builds across processes."""
    import fcntl
    from torch.utils.cpp_extension import _get_build_directory

    build = Path(_get_build_directory('gsplat_cuda', verbose=False))
    # gsplat may recreate its build directory and removes its own stale lock.
    # This lock lives beside the build directory and is released on process exit.
    with (build.parent / '.gsnav_gsplat.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        os.environ.setdefault('MAX_JOBS', '1')
        from gsplat import rasterization
        from gsplat.cuda import _backend

        if _backend._C is None:
            raise RuntimeError('gsplat CUDA extension unavailable; run scripts/setup.sh with a CUDA toolchain')
    return rasterization


@dataclass(frozen=True)
class RenderedView:
    rgb:np.ndarray
    depth_m:np.ndarray
    alpha:np.ndarray
    K:np.ndarray
    T_navigation_camera:np.ndarray


class HeightSlice:
    """A display-only cutaway selected by Gaussian center height."""

    def __init__(self, source, frame, max_height):
        self.source = source
        self.sh_degree = source.sh_degree
        sign = frame.rotation[2, frame.source_up_index]
        height = (sign*source.vertices[frame.source_up[-1]]-frame.floor_source)*frame.scale_m
        self.indices = np.flatnonzero((height >= -.35) & (height <= max_height))

    def activated(self):
        return self.source.activated(self.indices)


class GaussianRenderer:
    def __init__(self,gaussians,frame,*,device='cuda'):
        if device!='cuda' or not torch.cuda.is_available():
            raise RuntimeError('this renderer requires CUDA gsplat; no point-cloud rendering fallback')
        torch.set_num_threads(1)
        self.frame,self.device,self.degree=frame,device,gaussians.sh_degree
        arrays=gaussians.activated()
        if not all(np.isfinite(x).all() for x in arrays):raise ValueError('nonfinite Gaussian parameters')
        self.means,self.quats,self.scales,self.opacities,self.colors=[torch.as_tensor(x,device=device).contiguous() for x in arrays]

    def render(self,T_navigation_camera,K,width=320,height=240):
        rasterization=load_rasterization()
        source_pose=self.frame.camera_in_source(T_navigation_camera)
        view=torch.as_tensor(inverse(source_pose)[None],device=self.device,dtype=torch.float32)
        Ks=torch.as_tensor(np.asarray(K)[None],device=self.device,dtype=torch.float32)
        with torch.no_grad():
            image,alpha,_=rasterization(self.means,self.quats,self.scales,self.opacities,self.colors,
                view,Ks,width,height,sh_degree=self.degree,packed=True,
                render_mode='RGB+ED',near_plane=.04/self.frame.scale_m,
                far_plane=60./self.frame.scale_m,radius_clip=.3)
            rgb=(image[0,...,:3].clamp(0,1)*255).byte().cpu().numpy()
            depth=image[0,...,3].cpu().numpy()*self.frame.scale_m
            mask=alpha[0,...,0].cpu().numpy()
        return RenderedView(rgb,depth,mask,np.asarray(K).copy(),np.asarray(T_navigation_camera).copy())
