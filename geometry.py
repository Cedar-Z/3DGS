"""Explicit transforms: T_A_B maps B coordinates to A coordinates."""
import math
import numpy as np
from scipy.spatial.transform import Rotation


def pose(x,y,yaw,z=.31):
    result=np.eye(4)
    c,s=math.cos(yaw),math.sin(yaw)
    result[:3,:3]=[[c,-s,0],[s,c,0],[0,0,1]]
    result[:3,3]=[x,y,z]
    return result


def inverse(T):
    result=np.eye(4);result[:3,:3]=T[:3,:3].T
    result[:3,3]=-result[:3,:3]@T[:3,3]
    return result


def transform(T,xyz):return np.asarray(xyz)@T[:3,:3].T+T[:3,3]


def wrap(a):return np.arctan2(np.sin(a),np.cos(a))


def xyzrpy(values):
    T=np.eye(4);T[:3,:3]=Rotation.from_euler('xyz',values[3:]).as_matrix();T[:3,3]=values[:3]
    return T


def camera_matrix(width=320,height=240,fov_deg=69.):
    f=width/(2*math.tan(math.radians(fov_deg)/2))
    return np.array([[f,0,(width-1)/2],[0,f,(height-1)/2],[0,0,1.]],np.float64)


def pixels_to_world(pixels,depth,K,T_world_camera):
    xy=np.asarray(pixels,float)
    camera=np.c_[(xy[:,0]-K[0,2])/K[0,0],(xy[:,1]-K[1,2])/K[1,1],np.ones(len(xy))]*depth[:,None]
    return transform(T_world_camera,camera)
