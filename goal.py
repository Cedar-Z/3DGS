"""A goal contains RGB pixels and calibration, never a stored map position."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .geometry import camera_matrix


def load_goal(path,intrinsics_path=None,*,fallback_fov=69.):
    path=Path(path);rgb=np.asarray(Image.open(path).convert('RGB'))
    calibration=Path(intrinsics_path) if intrinsics_path else path.with_suffix('.camera.json')
    if calibration.exists():
        data=json.loads(calibration.read_text());K=np.asarray(data['K'],float).reshape(3,3)
        if (data['width'],data['height'])!=(rgb.shape[1],rgb.shape[0]):
            raise ValueError('goal image size differs from its calibration')
    else:K=camera_matrix(rgb.shape[1],rgb.shape[0],fallback_fov)
    return rgb,K
