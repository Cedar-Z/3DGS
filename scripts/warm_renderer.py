import torch
from go2_gs_image_nav.rendering import load_rasterization

rasterization=load_rasterization()
means=torch.tensor([[0.,0.,2.]],device='cuda')
quat=torch.tensor([[1.,0.,0.,0.]],device='cuda')
scales=torch.full((1,3),.1,device='cuda')
opacity=torch.tensor([.9],device='cuda')
colors=torch.tensor([[1.,0.,0.]],device='cuda')
view=torch.eye(4,device='cuda')[None]
K=torch.tensor([[[60.,0.,31.5],[0.,60.,23.5],[0.,0.,1.]]],device='cuda')
r,a,_=rasterization(means,quat,scales,opacity,colors,view,K,64,48,render_mode='RGB+ED')
assert bool(torch.isfinite(r).all()) and float(a.max())>.1
print('Native Gaussian RGB+depth renderer ready:',r.shape)
