"""RGB-D observations and frontal obstacle detection for simulation."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RGBDFrame:
    frame_id:str
    timestamp:float
    rgb:np.ndarray
    depth_m:np.ndarray
    valid:np.ndarray
    K:np.ndarray
    T_base_camera:np.ndarray
    T_odometry_base:np.ndarray
    odometry_epoch:str
    metadata:dict


def frontal_obstacle(frame,*,maximum_speed_m_s=.35):
    # Stop-only current-depth guard. It is NOT a dynamic avoidance planner.
    depth=frame.depth_m[::4,::4];valid=frame.valid[::4,::4]&(depth>.07)&(depth<1.2)
    y,x=np.indices(depth.shape);x=x*4;y=y*4
    camera=np.stack(((x-frame.K[0,2])/frame.K[0,0]*depth,
        (y-frame.K[1,2])/frame.K[1,1]*depth,depth),-1)[valid]
    base=camera@frame.T_base_camera[:3,:3].T+frame.T_base_camera[:3,3]
    # Check the nose plus one sensor/control response interval, not a long
    # straight corridor that would veto already planned bends. Geometry is
    # the same .76 m Go2 body used by the map and collision simulation.
    front=.38+maximum_speed_m_s*.30+.03
    hits=(base[:,0]>.36)&(base[:,0]<front)&(abs(base[:,1])<.25)&(base[:,2]>-.19)&(base[:,2]<.34)
    return int(hits.sum())>=8
