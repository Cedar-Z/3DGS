"""Check scene assets, policy weights, and the Go2 simulator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import torch
import numpy
import scipy
import cv2
import mujoco
import gsplat
from ..configuration import load_config
from .scene import Scene
from .model import TemporalPolicy
from .atlas import GaussianAtlas


def main(argv=None):
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=root/'config/baseline.json')
    p.add_argument('--output',type=Path)
    args=p.parse_args(argv);config=load_config(args.config)
    scene=Scene(config);scene.render([*scene.map.world(scene.cells[0]),0.])
    GaussianAtlas(scene.root,scene.renderer,scene.mount,config)
    checkpoint=Path(config['local_policy']['checkpoint'])
    policy=TemporalPolicy(checkpoint,robot=config['robot'],camera=config['camera'],inference=config['gsnav'].get('inference'))
    embodiment=None
    if config['gsnav']['sampling'].get('plant')=='go2':
        from .quadruped import Go2Plant
        from .locomotion import GO2_ASSETS
        source=json.loads((GO2_ASSETS/'SOURCE_MANIFEST.json').read_text())
        for name,expected in source['files_sha256'].items():
            if hashlib.sha256((GO2_ASSETS/name).read_bytes()).hexdigest()!=expected:
                raise ValueError('Go2 simulator asset differs from provenance: '+name)
        plant=Go2Plant(scene.map,[*scene.map.world(scene.cells[0]),0.]);plant.initialise()
        if plant.model.nu!=12 or plant.foot_contacts<1 or plant.fallen:
            raise ValueError('the Go2 model failed its joint / ground-contact check')
        embodiment=dict(actuators=plant.model.nu,mjcf_commit=source['model_source']['commit'],
            locomotion_commit=source['controller_source']['commit'],verified_source_files=len(source['files_sha256']))
    report=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=numpy.__version__,
        scipy=scipy.__version__,opencv=cv2.__version__,mujoco=mujoco.__version__,gsplat=gsplat.__version__,
        cuda_home=os.environ.get('CUDA_HOME'),gpu=torch.cuda.get_device_name(),
        source_sha256=scene.manifest['source_sha256'],checkpoint_sha256=policy.sha256,checkpoint_step=policy.training_step,
        model_spec=policy.model.spec,inference=policy.inference,go2_simulator=embodiment)
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
