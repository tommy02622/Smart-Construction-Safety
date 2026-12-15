"""Local PPE object-box pilot, not a PPE-wearing or safety decision."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
from model_api.models import SSD

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT.parent / 'docs/ppe_intel_pilot_manifest.json'
SHA = {
    'frozen-ppe-truth.json':'198e2d6e66d45d1c249e75e241f145489d7a52e1de3e70a6c49aa124b199444d',
    'model.xml':'74325247be202731835da82071b051b1010a2af1cdbd8367ddb932b627ab68ab',
    'model.bin':'aa2a3ebcac06dca4d1f124274078bb7bfca361ee8f406808cacf2ad2a8f5a22f',
}
LABELS = ('safety_jacket', 'safety_helmet')


def digest(path):
    with path.open('rb') as s:
        return hashlib.file_digest(s, 'sha256').hexdigest()


def iou(a,b):
    inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union > 0 else 0


def get_frame(case, media_dir):
    source = media_dir / (case['id'] + '.mp4')
    if digest(source)!=case['source_sha256']:
        raise ValueError(f"source mismatch {case['id']}")
    cv = cv2.VideoCapture(str(source))
    try:
        for _ in range(case['frame']):
            ok, frame=cv.read()
            if not ok:
                raise ValueError(f"unexpected EOF {case['id']}")
    finally:
        cv.release()
    if digest(source)!=case['source_sha256']:
        raise ValueError(f"source changed {case['id']}")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--media-dir', type=Path, required=True)
    args = parser.parse_args()
    paths = {'frozen-ppe-truth.json': MANIFEST,
             'model.xml': args.model_dir/'model.xml',
             'model.bin': args.model_dir/'model.bin'}
    for name, expected in SHA.items():
        if digest(paths[name]) != expected:
            raise ValueError(f'pinned file mismatch: {name}')
    model = SSD.create_model(str(paths['model.xml']), device='CPU',
                             configuration={'confidence_threshold': .4}, preload=True)
    outputs, counts, elapsed = [], defaultdict(lambda: [0,0,0]), []
    for case in json.loads(MANIFEST.read_text())['clips']:
        frame = get_frame(case, args.media_dir)
        h,w=frame.shape[:2]
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t=perf_counter()
        out = model(frame)
        elapsed.append(perf_counter()-t)
        predictions=[]
        for box, score, label in zip(out.bboxes, out.scores, out.labels, strict=True):
            if not (0 <= label < len(LABELS) and math.isfinite(score) and 0 <= score <= 1):
                raise ValueError('unexpected output')
            points = [float(v)/d for v,d in zip(box,(w,h,w,h),strict=True)]
            if not (0<=points[0]<points[2]<=1 and 0<=points[1]<points[3]<=1):
                raise ValueError('unexpected output geometry')
            predictions.append(dict(label=LABELS[label], score=float(score), xyxy=points))
        for label in LABELS:
            truth=[x['xyxy'] for x in case['boxes'] if x['label']==label]
            guesses=[p for p in predictions if p['label']==label]
            for p in sorted(guesses,key=lambda x:-x['score']):
                best=max(range(len(truth)),key=lambda i:iou(p['xyxy'],truth[i]),default=-1)
                if best>=0 and iou(p['xyxy'],truth[best])>=.5:
                    p['matched_iou']=iou(p['xyxy'],truth.pop(best))
                    counts[label][0]+=1
                else:
                    counts[label][1]+=1
            counts[label][2]+=len(truth)
        outputs.append({k:case[k] for k in ('id','source_sha256','frame')}|{'predictions':predictions})
    print(json.dumps(dict(model=SHA['model.xml'],confidence=.4,matching_iou=.5,
                          elapsed_median_ms=median(elapsed)*1000,
                          metrics={k:dict(zip(['tp','fp','fn'],v)) for k,v in counts.items()},
                          results=outputs),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
