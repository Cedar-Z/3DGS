"""Create a new scene configuration without editing navigation/model source."""
import argparse
import json
import os
from pathlib import Path
from ..map import GaussianMap


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parents[1]
    p.add_argument('--name',required=True);p.add_argument('--ply',type=Path,required=True)
    p.add_argument('--source-up',choices=['x','y','z','-x','-y','-z'],required=True)
    p.add_argument('--scale',type=float,default=1.);p.add_argument('--floor',default='auto')
    p.add_argument('--camera-json',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args(argv)
    if not args.name.replace('_','').replace('-','').isalnum():p.error('scene name must contain letters, numbers, - or _')
    output=args.output or root/'config'/f'{args.name}.json'
    if output.exists():p.error('configuration exists; choose a new name/output')
    source=GaussianMap(args.ply);config=json.loads((root/'config/baseline.json').read_text())
    config['map']=dict(ply=os.path.relpath(source.path,output.parent),source_up=args.source_up,
        scale_m=args.scale,floor_source='auto' if args.floor=='auto' else float(args.floor))
    config['prepared']=os.path.relpath(root/'assets/scenes'/args.name,output.parent)
    if args.camera_json:config['camera']=json.loads(args.camera_json.read_text())
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(config,indent=2))
    print(json.dumps(dict(config=str(output),gaussians=source.count,sh_degree=source.sh_degree,
                          next='gsnav.cli prepare --config '+str(output))))


if __name__=='__main__':main()
