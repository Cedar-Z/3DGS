"""Image -> 3D Gaussian map pose using rendered features and geometric PnP.

No image filename, target pose or simulator state is used by localization.
"""
from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
import time
import cv2
import numpy as np
from .geometry import pixels_to_world,inverse,transform


@dataclass(frozen=True)
class PoseEstimate:
    T_navigation_camera:np.ndarray
    inliers:int
    matches:int
    reprojection_median_px:float
    reference_view:int
    elapsed_ms:float


class Features:
    def __init__(self,maximum=900):
        cv2.setNumThreads(1)
        self.sift=cv2.SIFT_create(nfeatures=maximum,contrastThreshold=.015)
    def extract(self,rgb):
        gray=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2GRAY)
        keypoints,descriptors=self.sift.detectAndCompute(gray,None)
        if descriptors is None:return np.empty((0,2),np.float32),np.empty((0,128),np.float32)
        points=np.array([k.pt for k in keypoints],np.float32)
        descriptors=np.sqrt(descriptors/np.maximum(descriptors.sum(1,keepdims=True),1e-8))
        return points,descriptors.astype(np.float32)


class VisualDatabase:
    def __init__(self,root):
        self.root=Path(root)
        self.manifest=json.loads((self.root/'views.json').read_text())
        poses=np.asarray([v['T_navigation_camera'] for v in self.manifest['views']])
        self.centers=poses[:,:3,3]
        self.forward=poses[:,:3,2]
        self.features=Features()
        with np.load(self.root/'retrieval.npz',allow_pickle=False) as x:
            self.vocabulary=x['vocabulary'];self.vectors=x['vectors'];self.idf=x['idf']
        self._cache=OrderedDict()
        self._vocabulary_matcher=cv2.BFMatcher(cv2.NORM_L2)
        self._vocabulary_matcher.add([self.vocabulary]);self._vocabulary_matcher.train()

    def _vector(self,descriptors):
        matches=self._vocabulary_matcher.match(descriptors)
        counts=np.bincount([m.trainIdx for m in matches],minlength=len(self.vocabulary)).astype(np.float32)
        vector=np.sqrt(counts)*self.idf
        return vector/max(np.linalg.norm(vector),1e-8)

    def view(self,index):
        if index not in self._cache:
            with np.load(self.root/f'view_{index:05d}.npz',allow_pickle=False) as x:
                self._cache[index]={k:x[k].copy() for k in x.files}
            if len(self._cache)>128:self._cache.popitem(last=False)
        self._cache.move_to_end(index)
        return self._cache[index]

    def localize(self,rgb,K,*,prior=None,candidates=None):
        started=time.perf_counter()
        # A query must not depend on how many previous queries happened to
        # consume OpenCV's RANSAC random state.
        cv2.setRNGSeed(19)
        points,descriptors=self.features.extract(rgb)
        if len(points)<12:raise ValueError('image has too few distinctive features')
        vector=self._vector(descriptors)
        ranked=np.argsort(self.vectors@vector)[::-1]
        if prior is not None:
            nearby=np.linalg.norm(self.centers-prior[:3,3],axis=1)<2.5
            if candidates is not None:
                # With a bounded tracking budget, prioritize references that
                # can see overlapping geometry from the odometry prediction.
                aligned=self.forward@prior[:3,2]>.5
                ranked=np.concatenate((ranked[(nearby&aligned)[ranked]],
                    ranked[(nearby&~aligned)[ranked]],ranked[~nearby[ranked]]))
            else:
                ranked=np.concatenate((ranked[nearby[ranked]],ranked[~nearby[ranked]]))
        best=None
        # A coarse appearance index ranks views; it is not evidence that a
        # textured query is unlocalizable. Verify the complete small map
        # database until a strong geometric match is found.
        for index in ranked if candidates is None else ranked[:candidates]:
            reference=self.view(int(index))
            if len(reference['descriptors'])<12:continue
            matcher=cv2.BFMatcher(cv2.NORM_L2)
            pairs=matcher.knnMatch(descriptors,reference['descriptors'],k=2)
            good=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<.75*b.distance]
            # One map feature cannot generate arbitrarily many PnP votes.
            unique={}
            for match in sorted(good,key=lambda m:m.distance):unique.setdefault(match.trainIdx,match)
            good=list(unique.values())
            if len(good)<12:continue
            world=np.array([reference['world_points'][m.trainIdx] for m in good],np.float64)
            image=np.array([points[m.queryIdx] for m in good],np.float64)
            ok,rvec,tvec,inliers=cv2.solvePnPRansac(world,image,np.asarray(K,np.float64),None,
                iterationsCount=300,reprojectionError=3.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers)<12:continue
            ids=inliers[:,0]
            rvec,tvec=cv2.solvePnPRefineLM(world[ids],image[ids],K,None,rvec,tvec)
            projected,_=cv2.projectPoints(world[ids],rvec,tvec,K,None)
            error=np.linalg.norm(projected[:,0]-image[ids],axis=1)
            camera_from_world=np.eye(4);camera_from_world[:3,:3]=cv2.Rodrigues(rvec)[0]
            camera_from_world[:3,3]=tvec[:,0]
            T=inverse(camera_from_world)
            positive=(transform(camera_from_world,world[ids])[:,2]>.05).mean()
            if positive<.95 or np.median(error)>2.5:continue
            estimate=PoseEstimate(T,len(ids),len(good),float(np.median(error)),int(index),
                                  (time.perf_counter()-started)*1000.)
            if best is None or estimate.inliers>best.inliers:best=estimate
            if estimate.inliers>=45 and estimate.reprojection_median_px<1.:break
        if best is None:raise ValueError('no geometrically verified image-to-Gaussian-map pose')
        return best


def build_database(root,renderer,poses,K,width,height,*,maximum_features=900):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    extractor=Features(maximum_features)
    all_descriptors=[];entries=[]
    for i,T in enumerate(poses):
        view=renderer.render(T,K,width,height)
        pixels,descriptors=extractor.extract(view.rgb)
        ij=np.rint(pixels).astype(int)
        valid=(ij[:,0]>=0)&(ij[:,0]<width)&(ij[:,1]>=0)&(ij[:,1]<height)
        ij=ij[valid];pixels=pixels[valid];descriptors=descriptors[valid]
        depths=view.depth_m[ij[:,1],ij[:,0]]
        mask=(view.alpha[ij[:,1],ij[:,0]]>.7)&np.isfinite(depths)&(depths>.10)&(depths<25.)
        pixels,descriptors,depths=pixels[mask],descriptors[mask],depths[mask]
        world=pixels_to_world(pixels,depths,K,T)
        np.savez_compressed(root/f'view_{i:05d}.npz',pixels=pixels,descriptors=descriptors,
                            world_points=world.astype(np.float32))
        entries.append(dict(index=i,T_navigation_camera=T.tolist(),features=len(pixels)))
        all_descriptors.append(descriptors)
        if i%20==0:print(json.dumps(dict(database_views=i+1,features=len(pixels))),flush=True)
    sample=np.concatenate([d[::max(1,len(d)//80)] for d in all_descriptors if len(d)])
    if len(sample)<64:raise ValueError('rendered map has insufficient texture for visual localization')
    rng=np.random.default_rng(19)
    if len(sample)>16000:sample=sample[rng.choice(len(sample),16000,replace=False)]
    cv2.setRNGSeed(19)
    _,_,vocabulary=cv2.kmeans(sample.astype(np.float32),64,None,
        (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,40,.001),3,cv2.KMEANS_PP_CENTERS)
    matcher=cv2.BFMatcher(cv2.NORM_L2);matcher.add([vocabulary]);matcher.train()
    histograms=[]
    for d in all_descriptors:
        matches=matcher.match(d) if len(d) else []
        histograms.append(np.bincount([m.trainIdx for m in matches],minlength=64))
    histograms=np.asarray(histograms,np.float32)
    idf=np.log((len(histograms)+1)/(1+(histograms>0).sum(0))).astype(np.float32)+1
    vectors=np.sqrt(histograms)*idf
    vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)
    np.savez_compressed(root/'retrieval.npz',vocabulary=vocabulary,idf=idf,vectors=vectors,
                        method=np.array('deterministic_exact_RootSIFT_BoW'))
    (root/'views.json').write_text(json.dumps(dict(format='gs-image-nav-views-v1',
        width=width,height=height,K=K.tolist(),views=entries),indent=2))
    return dict(views=len(entries),total_features=sum(e['features'] for e in entries))


def reindex_database(root):
    """Update retrieval from cached features; no map render or target labels."""
    root=Path(root);views=json.loads((root/'views.json').read_text())['views']
    with np.load(root/'retrieval.npz',allow_pickle=False) as x:vocabulary=x['vocabulary'].copy()
    matcher=cv2.BFMatcher(cv2.NORM_L2);matcher.add([vocabulary]);matcher.train()
    histograms=[]
    for i in range(len(views)):
        with np.load(root/f'view_{i:05d}.npz',allow_pickle=False) as x:d=x['descriptors'].copy()
        matches=matcher.match(d) if len(d) else []
        histograms.append(np.bincount([m.trainIdx for m in matches],minlength=len(vocabulary)))
    h=np.asarray(histograms,np.float32)
    idf=np.log((len(h)+1)/(1+(h>0).sum(0))).astype(np.float32)+1
    vectors=np.sqrt(h)*idf;vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)
    np.savez_compressed(root/'retrieval.npz',vocabulary=vocabulary,idf=idf,vectors=vectors,
                        method=np.array('deterministic_exact_RootSIFT_BoW'))
