"""Prepare one supplied Gaussian PLY and its image/3D correspondence database."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from .configuration import load_config,DEFAULT_CONFIG,rig,intrinsics
from .map import GaussianMap,MapFrame
from .geometry import pose
from .navigation_map import MapConfig,build_navigation_map
from .rendering import GaussianRenderer
from .localization import build_database


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args(argv);config=load_config(args.config)
    root=Path(config['prepared']);root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists() and not args.force:
        raise ValueError('prepared map exists; use --force to explicitly rebuild this derived cache')
    source=GaussianMap(config['map']['ply'])
    floor=config['map']['floor_source'];floor_diagnostic=None
    if floor=='auto':floor,floor_diagnostic=source.estimate_floor(config['map']['source_up'],config['map']['scale_m'])
    frame=MapFrame(config['map']['source_up'],config['map']['scale_m'],float(floor))
    navigation,report=build_navigation_map(source,frame,MapConfig(**config.get('navigation_map',{})))
    navigation.save(root/'navigation.npz')
    anchors=navigation.anchors(config['database']['spacing_m'])
    mount=rig(config);K=intrinsics(config)
    cameras=[pose(*xy,yaw,z=config['camera']['body_height_m'])@mount for xy in anchors
             for yaw in np.linspace(-math.pi,math.pi,config['database']['yaw_views'],endpoint=False)]
    image=np.full((*navigation.free.shape,3),35,np.uint8)
    image[navigation.floor]=[135,135,135];image[navigation.free]=[70,180,110];image[navigation.obstacles]=[220,90,65]
    Image.fromarray(image.transpose(1,0,2)[::-1]).save(root/'navigation_preview.png')
    renderer=GaussianRenderer(source,frame)
    camera=config['camera'];tiles=[]
    for i in np.linspace(0,len(cameras)-1,min(6,len(cameras)),dtype=int):
        view=renderer.render(cameras[i],K,camera['width'],camera['height']);tiles.append(view.rgb)
    if len(tiles)==6:Image.fromarray(np.concatenate((np.concatenate(tiles[:3],axis=1),np.concatenate(tiles[3:],axis=1)),axis=0)).save(root/'render_preview.jpg')
    features=build_database(root/'views',renderer,cameras,K,camera['width'],camera['height'])
    digest=hashlib.sha256()
    with source.path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    manifest=dict(format='go2-gs-image-navigation-v1',source_ply=str(source.path),
        source_sha256=digest.hexdigest(),source_gaussians=source.count,sh_degree=source.sh_degree,
        map_frame=asdict(frame),floor_estimation=floor_diagnostic,configuration=config,
        navigation=report,visual_database=features,
        map_type='anisotropic_3D_Gaussian_radiance_field',localization='rendered_SIFT_3D_correspondences_PnP',
        navigation_scope='single_floor_static_map_position_only_image_goal')
    pending=root/'manifest.pending';pending.write_text(json.dumps(manifest,indent=2));pending.replace(root/'manifest.json')
    print(json.dumps(manifest),flush=True)


if __name__=='__main__':main()
