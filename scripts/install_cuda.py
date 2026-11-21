"""Install a project-private NVIDIA CUDA 12.8 compiler for Torch cu128 JIT."""
import hashlib,json,tarfile,urllib.request
from pathlib import Path
import tempfile
ROOT=Path(__file__).resolve().parents[1]
BASE='https://developer.download.nvidia.com/compute/cuda/redist/'

def main():
    target=ROOT/'.cuda'
    if (target/'bin/nvcc').is_file():return
    metadata=json.load(urllib.request.urlopen(BASE+'redistrib_12.8.1.json',timeout=30))
    target.mkdir(parents=True,exist_ok=True)
    for name in ('cuda_nvcc','cuda_cudart','cuda_cccl'):
        item=metadata[name]['linux-x86_64']
        print('Installing private toolkit component:',name,flush=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            archive=Path(temp)/'package.tar.xz'
            urllib.request.urlretrieve(BASE+item['relative_path'],archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest()!=item['sha256']:
                raise RuntimeError('NVIDIA archive checksum mismatch')
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    parts=Path(member.name).parts[1:]
                    if not parts:continue
                    if '..' in parts or Path(*parts).is_absolute():raise ValueError('invalid archive path')
                    member.name=str(Path(*parts))
                    tar.extract(member,target)
    print('Project-private CUDA ready:',target)
if __name__=='__main__':main()
