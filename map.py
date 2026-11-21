"""Read standard 3DGS PLY without converting its radiance field into a point cloud."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import math
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class MapFrame:
    # Navigation: right-handed, Z up. Rendering remains in the SOURCE frame
    # so rotating a map cannot silently invalidate its SH color coefficients.
    source_up: str = 'y'
    scale_m: float = 1.
    floor_source: float = 0.

    def __post_init__(self):
        if self.source_up not in ('x', 'y', 'z', '-x', '-y', '-z') or not 0 < self.scale_m < 1000.:
            raise ValueError('explicit source up axis and positive metric scale required')

    @property
    def rotation(self):
        positive = {'z':np.eye(3), 'y':np.array([[1.,0,0],[0,0,-1],[0,1,0]]),
                    'x':np.array([[0.,1,0],[0,0,1],[1,0,0]])}[self.source_up[-1]]
        return np.diag([1.,-1.,-1.]) @ positive if self.source_up.startswith('-') else positive

    @property
    def source_up_index(self):
        return 'xyz'.index(self.source_up[-1])

    def to_navigation(self, points):
        result = np.asarray(points)@self.rotation.T*self.scale_m
        result[..., 2] -= self.floor_source*self.scale_m
        return result

    def camera_in_source(self, T_navigation_camera):
        T = np.asarray(T_navigation_camera).copy()
        T[:3, :3] = self.rotation.T@T[:3, :3]
        p = T[:3,3]/self.scale_m
        p[2] += self.floor_source
        T[:3,3] = self.rotation.T@p
        return T


class GaussianMap:
    def __init__(self, path):
        self.path = Path(path).resolve()
        properties, count, fmt, element = [], None, None, None
        with self.path.open('rb') as f:
            if f.readline().strip() != b'ply':raise ValueError('expected PLY')
            for _ in range(512):
                line = f.readline().decode('ascii').strip()
                fields = line.split()
                if not fields: continue
                if fields[0] == 'format': fmt = fields[1]
                elif fields[0] == 'element':
                    element = fields[1]
                    if element == 'vertex':count = int(fields[2])
                elif fields[0] == 'property' and element == 'vertex':
                    types={'float':'<f4','float32':'<f4','double':'<f8','uchar':'u1'}
                    if len(fields) != 3 or fields[1] not in types:
                        raise ValueError('unsupported vertex PLY property')
                    properties.append((fields[2], types[fields[1]]))
                elif line == 'end_header':break
            else:raise ValueError('oversized PLY header')
            offset=f.tell()
        if fmt != 'binary_little_endian' or count is None or count < 1:
            raise ValueError('binary little endian vertex PLY required')
        dtype=np.dtype(properties)
        if self.path.stat().st_size < offset+count*dtype.itemsize:
            raise ValueError('truncated Gaussian PLY')
        self.vertices=np.memmap(self.path,dtype=dtype,mode='r',offset=offset,shape=(count,))
        names=set(dtype.names)
        required={'x','y','z','opacity',*(f'rot_{i}' for i in range(4)),
                  *(f'scale_{i}' for i in range(3)),*(f'f_dc_{i}' for i in range(3))}
        if not required <= names:
            raise ValueError('PLY lacks 3D Gaussian parameters; ordinary point clouds need explicit conversion')
        self.count=count
        self.sh_rest=sorted((n for n in names if n.startswith('f_rest_')),key=lambda n:int(n[7:]))
        self.sh_degree=math.isqrt(len(self.sh_rest)//3+1)-1
        if (self.sh_degree+1)**2*3 != len(self.sh_rest)+3:
            raise ValueError('inconsistent spherical harmonic coefficients')

    def array(self, names, indices=None):
        v=self.vertices if indices is None else self.vertices[indices]
        return np.stack([v[n] for n in names],-1).astype(np.float32)

    @property
    def xyz(self):return self.array(('x','y','z'))

    def activated(self, indices=None):
        xyz=self.array(('x','y','z'),indices)
        q=self.array([f'rot_{i}' for i in range(4)],indices)
        q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
        scales=np.exp(self.array([f'scale_{i}' for i in range(3)],indices).clip(-20,10))
        opacity=1/(1+np.exp(-self.array(['opacity'],indices)[:,0].clip(-30,30)))
        dc=self.array([f'f_dc_{i}' for i in range(3)],indices)[:,None,:]
        if self.sh_rest:
            rest=self.array(self.sh_rest,indices).reshape(-1,3,len(self.sh_rest)//3).transpose(0,2,1)
            colors=np.concatenate((dc,rest),1)
        else:colors=dc
        return xyz,q,scales,opacity,colors

    def summary(self):
        xyz,q,s,a,_=self.activated()
        return dict(path=str(self.path),gaussians=self.count,sh_degree=self.sh_degree,
            quantile_xyz=np.quantile(xyz,[.001,.01,.5,.99,.999],axis=0).tolist(),
            scale_quantiles=np.quantile(s,[.01,.5,.99],axis=0).tolist(),
            opacity_quantiles=np.quantile(a,[.01,.5,.99]).tolist(),
            finite=bool(np.isfinite(xyz).all() and np.isfinite(s).all()))

    def estimate_floor(self, source_up='y', scale_m=1.):
        # Flat-floor preparation only; the result is stored explicitly in the
        # prepared map and can be overridden, never changed online.
        indices=np.arange(0,self.count,max(1,self.count//250000))
        xyz,q,scales,opacity,_=self.activated(indices)
        frame=MapFrame(source_up,scale_m)
        up=frame.source_up_index
        rotations=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
        normal=rotations[np.arange(len(q)),:,scales.argmin(1)]
        valid=(abs(normal[:,up])>.85)&(opacity>.3)&(scales.min(1)*scale_m<.08)
        z=xyz[valid,up]*frame.rotation[2,up]*scale_m
        if len(z)<100:raise ValueError('no reliable horizontal surface; supply --floor-source')
        low,high=np.quantile(z,[.001,.999])
        edges=np.arange(low,high+.025,.025)
        counts,edges=np.histogram(z,bins=edges)
        # Prefer the lowest well-supported plane (floor, not tables/ceiling).
        peaks=np.flatnonzero((counts>=.2*counts.max()) &
             (counts>=np.r_[0,counts[:-1]]) & (counts>=np.r_[counts[1:],0]))
        if not len(peaks):raise ValueError('floor histogram is ambiguous; supply --floor-source')
        peak=peaks[0];center=.5*(edges[peak]+edges[peak+1])
        floor=float(np.median(z[abs(z-center)<.035]))
        return floor/scale_m,dict(horizontal_samples=len(z),histogram_peaks_m=edges[peaks].tolist(),
                          method='lowest_supported_horizontal_Gaussian_plane')
