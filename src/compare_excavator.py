"""Compare legacy and stabilized excavator image-plane circles; never clearance."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .excavator_policy import Recovery
    from .infer_onnx import SIZE, open_model, overlaps, tensor, archived_box_pixels
else:
    from excavator_policy import Recovery
    from infer_onnx import SIZE, open_model, overlaps, tensor, archived_box_pixels


def mask_from_prototypes(proto, coefficients, model_box, geometry, shape, cv2):
    """Crop logits on the model grid, undo letterbox, return source-pixel mask."""
    if (proto.shape != (32,160,160) or coefficients.shape != (32,)
            or not np.isfinite(proto).all() or not np.isfinite(coefficients).all()):
        raise ValueError('unexpected prototypes or mask coefficients')
    logits = (coefficients @ proto.reshape(32, -1)).reshape(160,160)
    grid = np.arange(160, dtype=float)
    x1,y1,x2,y2 = np.clip(np.asarray(model_box)/4,0,160)
    logits *= ((grid[None,:] >= x1) & (grid[None,:] < x2) &
               (grid[:,None] >= y1) & (grid[:,None] < y2))
    full = cv2.resize(logits,(SIZE,SIZE),interpolation=cv2.INTER_LINEAR)
    l,t,sw,sh = geometry
    h,w = shape
    unpadded = cv2.resize(full[t:t+sh,l:l+sw],(w,h),interpolation=cv2.INTER_LINEAR)
    # Explicit source box clipping prevents interpolation leaking outside the model box.
    x1,y1,x2,y2 = np.rint((np.asarray(model_box)-[l,t,l,t])/[sw,sh,sw,sh]*[w,h,w,h]).astype(int)
    x1,x2=np.clip([x1,x2],0,w); y1,y2=np.clip([y1,y2],0,h)
    out = np.zeros((h,w),dtype=np.uint8)
    out[y1:y2,x1:x2] = unpadded[y1:y2,x1:x2] > 0
    return out


def excavator_candidates(raw, conf=.25):
    if raw.shape != (1,54,8400) or not np.isfinite(raw).all():
        raise ValueError('unexpected detector output')
    rows=raw[0].T
    probabilities=rows[:,4:22]
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError('unexpected detector scores')
    idx=np.flatnonzero((probabilities.argmax(axis=1)==3)&(probabilities[:,3]>=conf))
    idx=idx[np.argsort(-probabilities[idx,3],kind='stable')[:1000]]
    boxes=archived_box_pixels(rows[idx,:4])
    keep=np.flatnonzero((boxes[:,2:]>boxes[:,:2]).all(axis=1))
    out=[]
    while keep.size and len(out) < 2:
        i=keep[0];s=int(idx[i])
        out.append((boxes[i],float(probabilities[s,3]),rows[s,22:]))
        rest=keep[1:]
        keep=rest[overlaps(boxes[i],boxes[rest])<=.45]
    return out


def legacy_circle(mask, cv2):
    """Replicate original moments/max/+20 for one external contour.

    For disconnected masks use the area-weighted mean moments and all contours,
    an explicit proxy rather than an exact copy of Ultralytics segment merging.
    """
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    moments=[cv2.moments(p) for p in contours]
    area=sum(m['m00'] for m in moments)
    if area <= 0:
        return None
    c=np.array([int(sum(m[k] for m in moments)/area) for k in ('m10','m01')])
    p=np.concatenate(contours).reshape(-1,2)
    return np.r_[c,int(np.linalg.norm(p-c,axis=1).max()+20)]


def robust_circle(mask, cv2):
    if np.count_nonzero(mask) < 32:
        return None
    # A small opening removes isolated pixels and one-pixel tendrils.
    clean=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    cnt,labels,stats,_=cv2.connectedComponentsWithStats(clean)
    if cnt <= 1:
        return None
    i=int(stats[1:,cv2.CC_STAT_AREA].argmax())+1
    kept=int(stats[i,cv2.CC_STAT_AREA])
    if kept < 32 or kept/np.count_nonzero(mask) < .50:
        return None
    ys,xs=np.where(labels==i)
    c=np.array([np.median(xs),np.median(ys)])
    distance=np.hypot(xs-c[0],ys-c[1])
    # Pixel-space diagnostic only; buffer intentionally same as old estimator.
    return np.r_[c,np.quantile(distance,.99)+20]


class SingleTrack:
    def __init__(self, fps, tau=.12, confirm=2):
        if not math.isfinite(fps) or fps <= 0 or tau <= 0 or confirm < 1:
            raise ValueError('invalid FPS or tracker settings')
        self.alpha=1-math.exp(-1/(fps*tau))
        self.confirm=confirm
        self.reset()

    def reset(self):
        self.circle=None
        self.last_box=None
        self.streak=0

    def step(self, observation, box):
        if observation is None or box is None:
            self.reset()
            return None,'missing_or_unreliable_mask'
        box=np.asarray(box,dtype=np.float32)
        observation=np.asarray(observation,dtype=np.float64)
        if self.last_box is not None and overlaps(box,self.last_box[None])[0] < .15:
            self.reset()
        self.last_box=box.copy()
        self.streak+=1
        if self.circle is None:
            self.circle=observation.copy()
        else:
            self.circle+=self.alpha*(observation-self.circle)
        if self.streak < self.confirm:
            return None,'reacquiring'
        return self.circle.copy(),'observed'


def compare(mask, box, tracker, cv2, count=1):
    if count != 1 or mask is None:
        tracker.reset()
        return None,None,'ambiguous' if count > 1 else 'not_detected'
    old=legacy_circle(mask,cv2)
    new,state=tracker.step(robust_circle(mask,cv2),box)
    return old,new,state


def coverage(mask, circle):
    if mask is None or circle is None:
        return None
    y,x=np.where(mask)
    if not x.size:
        return None
    return float(np.mean(np.hypot(x-circle[0],y-circle[1])<=circle[2]))


def row_for(mask,box,tracker,cv2,frame,fps,count,score=None):
    old,new,state=compare(mask,box,tracker,cv2,count)
    return {'frame':frame,'sec':(frame-1)/fps,'fps':fps,'class3_candidates':count,'score':score,
            'mask_pixels':int(mask.sum()) if mask is not None else None,
            'legacy_px':old.tolist() if old is not None else None,
            'stabilized_px':new.tolist() if new is not None else None,
            'track':'OBSERVED_2D' if new is not None else 'UNKNOWN','detail':state,
            'legacy_mask_coverage':coverage(mask,old),'stabilized_mask_coverage':coverage(mask,new)}


def summarize(rows):
    # Only paired adjacent frames with both approaches; no gaps or unknowns are bridged.
    pairs=[(a,b) for a,b in zip(rows,rows[1:]) if all(
        r[k] is not None for r in (a,b) for k in ('legacy_px','stabilized_px'))]
    out={'frames':len(rows),'fps':rows[0]['fps'],
         'one_candidate':sum(r['class3_candidates']==1 for r in rows),
         'unknown':sum(r['stabilized_px'] is None for r in rows),'paired_adjacent':len(pairs)}
    for name in ('legacy','stabilized'):
        delta=np.asarray([np.asarray(b[name+'_px'])-a[name+'_px'] for a,b in pairs])
        def stats(xs):
            return [float(np.median(xs)),float(np.quantile(xs,.95))] if len(xs) else None
        out[name]={'center_step_median_p95_px':stats(np.linalg.norm(delta[:,:2],axis=1)) if len(delta) else None,
                   'radius_step_median_p95_px':stats(np.abs(delta[:,2])) if len(delta) else None,
                   'mask_coverage_median_p05':None}
        cover=[r[name+'_mask_coverage'] for r in rows if r['legacy_px'] is not None and r['stabilized_px'] is not None]
        if cover:
            out[name]['mask_coverage_median_p05']=[float(np.median(cover)),float(np.quantile(cover,.05))]
    return out


def run(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=Path('models/best.onnx'))
    parser.add_argument('--max-frames',type=int,default=600)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--confidence',type=float,default=.25)
    parser.add_argument('--recovery-confidence', type=float,
                        help='opt-in: accept recent strong-track matches only above this cutoff')
    args=parser.parse_args(argv)
    if not (args.max_frames>=1 and args.threads>=1 and 0<args.confidence<=1):
        parser.error('invalid frame cap, thread count or confidence')
    if (args.recovery_confidence is not None
            and not 0 < args.recovery_confidence < args.confidence):
        parser.error('recovery confidence must be positive and below confidence')
    import cv2
    import onnxruntime as ort
    cv2.setNumThreads(args.threads)
    network,inp,head=open_model(args.model,ort,args.threads)
    proto=network.get_outputs()[1].name
    if not args.input.is_file():
        raise ValueError('input is not a local video')
    cap=cv2.VideoCapture(str(args.input))
    rows=[]
    try:
        if not cap.isOpened():
            raise ValueError('could not open input video')
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        track=SingleTrack(fps)
        policy = (None if args.recovery_confidence is None else
                  Recovery(fps, low=args.recovery_confidence, high=args.confidence))
        for i in range(1,args.max_frames+1):
            ok,frame=cap.read()
            if not ok:
                break
            batch,geo=tensor(frame,cv2)
            raw,prot=network.run([head,proto],{inp:batch})
            cut = args.confidence if policy is None else policy.low
            candidates=excavator_candidates(raw,cut)
            mask=box=score=None
            if policy is None:
                selected = candidates[0] if len(candidates) == 1 else None
                source = None
            else:
                selected, source = policy.choose(candidates)
            if selected is not None:
                box,score,coef=selected
                mask=mask_from_prototypes(prot[0],coef,box,geo,frame.shape[:2],cv2)
            count = len(candidates) if policy is None else (1 if selected else (2 if source == 'ambiguous' else 0))
            row=row_for(mask,box,track,cv2,i,fps,count,score)
            if policy is not None:
                if selected is not None:
                    policy.observe(source, box, row['detail'] != 'missing_or_unreliable_mask')
                elif source == 'weak_no_match':
                    row['detail'] = source
                row['confidence_source'] = source if selected is not None else None
            rows.append(row)
            print(json.dumps(row,allow_nan=False))
    finally:
        cap.release()
    if not rows:
        raise ValueError('no decodable frames')
    print(json.dumps(summarize(rows),allow_nan=False),file=sys.stderr)
    return 0


if __name__=='__main__':
    try:
        sys.exit(run())
    except (ValueError,OSError,ImportError) as exc:
        print(f'error: {exc}',file=sys.stderr)
        sys.exit(2)
