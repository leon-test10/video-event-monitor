"""Megvii YOLOX-Tiny original 416x416 ONNX (outputs raw grid coordinates)."""
from engine import Detection, iou
import numpy as np

def decode(raw,ratio,w,h,offset=(0,0),image_shape=None,thresholds=(.35,.33),size=416):
    out=np.asarray(raw)
    if out.ndim!=3 or out.shape[0]!=1 or out.shape[2]!=85:
        raise ValueError("expect YOLOX raw COCO export: 1 x anchors x 85")
    grids=[]; strides=[]
    for s in (8,16,32):
        t=np.arange(size//s)
        gx,gy=np.meshgrid(t,t)
        grids.append(np.stack((gx,gy),axis=-1).reshape(-1,2))
        strides.append(np.full((len(t)**2,1),s))
    g=np.concatenate(grids); st=np.concatenate(strides)
    if len(g)!=out.shape[1] or not np.isfinite(out).all():
        raise ValueError("model output does not match declared input size or is non-finite")
    y=out[0]; xy=(y[:,:2]+g)*st/ratio
    wh=np.exp(y[:,2:4].clip(-12,12))*st/ratio
    ox,oy=offset
    iw,ih=image_shape or (w,h)
    result=[]
    for k,name,threshold in zip((0,67),("person","cell phone"),thresholds):
        score=y[:,4]*y[:,5+k]
        chosen=[]
        indices=np.flatnonzero(score>=threshold)
        for i in indices[np.argsort(score[indices])[::-1][:100]]:
            u,v=xy[i]; W,H=wh[i]
            b=((np.clip(u-W/2,0,w)+ox)/iw,(np.clip(v-H/2,0,h)+oy)/ih,
               (np.clip(u+W/2,0,w)+ox)/iw,(np.clip(v+H/2,0,h)+oy)/ih)
            if b[2]>b[0] and b[3]>b[1] and all(iou(b,prior.box)<.45 for prior in chosen):
                chosen.append(Detection(name,tuple(float(q) for q in b),float(score[i])))
        result.extend(chosen)
    return result

class YOLOX:
    def __init__(self, weights, device):
        import cv2
        import onnxruntime as ort
        self.cv=cv2
        ort.disable_telemetry_events()
        providers=["CPUExecutionProvider"]
        if device=="cuda":
            if hasattr(ort,"preload_dlls"):
                ort.preload_dlls()
            providers.insert(0,"CUDAExecutionProvider")
        self.s=ort.InferenceSession(str(weights),providers=providers)
        self.provider=self.s.get_providers()[0]
        if device=="cuda" and self.provider!="CUDAExecutionProvider":
            raise RuntimeError("CUDA initialization failed; CPU fallback is not accepted for CUDA benchmark")
        self.inp=self.s.get_inputs()[0]
        if len(self.inp.shape)!=4 or any(isinstance(h,int) and h!=n for h,n in zip(self.inp.shape,(1,3,416,416))):
            raise ValueError("expected YOLOX-Tiny 416x416 ONNX export")

    def infer(self, frame, thresholds, crop=None):
        ih,iw=frame.shape[:2]
        ox,oy,X,Y=crop or (0,0,iw,ih)
        image=frame[oy:Y,ox:X]
        h,w=image.shape[:2]; r=min(416/w,416/h)
        nw,nh=max(1,int(w*r)),max(1,int(h*r))
        p=np.full((416,416,3),114,np.uint8)
        p[:nh,:nw]=self.cv.resize(image,(nw,nh),interpolation=self.cv.INTER_LINEAR)
        inp=np.ascontiguousarray(p.transpose(2,0,1)[None],dtype=np.float32)
        raw=self.s.run(None,{self.inp.name:inp})[0]
        return decode(raw,r,w,h,(ox,oy),(iw,ih),thresholds)
