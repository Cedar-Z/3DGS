"""Rectified live RGB-D -> training pinhole camera using measured intrinsics."""
import cv2
import numpy as np


def canonical_rgbd(rgb,depth,valid,source_K,target_K,size):
    width,height=size
    if rgb.shape[:2]==(height,width) and np.allclose(source_K,target_K,rtol=1e-4,atol=1e-3):
        return rgb,np.where(valid,depth,0.)
    y,x=np.mgrid[:height,:width]
    rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(target_K).T
    pixels=rays@np.asarray(source_K).T
    mx=(pixels[...,0]/pixels[...,2]).astype(np.float32)
    my=(pixels[...,1]/pixels[...,2]).astype(np.float32)
    inside=(mx>=0)&(my>=0)&(mx<=rgb.shape[1]-1)&(my<=rgb.shape[0]-1)
    if float(inside.mean())<.98:
        raise ValueError('live camera does not cover training FOV; update calibration and retrain for that camera')
    color=cv2.remap(rgb,mx,my,cv2.INTER_LINEAR)
    distance=cv2.remap(np.where(valid,depth,0.).astype(np.float32),mx,my,cv2.INTER_NEAREST)
    return color,distance
