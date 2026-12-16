"""Fit PPE heads on a pinned train subset and score before/after."""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

from src.audit_construction_ppe import SHA256, load_manifest, yolo_rows, zip_pairs
from src.evaluate_hazards import metrics
from src.score_construction_ppe_val import ground_truth, score_image

UPSTREAM = '5650961749fa93567c0d46fc7f43ea4f9e914107'
MODEL_SHA = 'd18309d0d7ea57048138885c4c6ecfcb1e24506fc6153b94ad484f8ab62c7115'
CONFIG_BLOB = '6f984c30c65857419deeeebfdf7dc4e7d7bce6f8'
SEED = 6210
SCORE = .35
TRAIN_LIMIT = 160
JOINT_LIMIT = 400
NAMES = ('safety_helmet', 'safety_jacket')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def select_train(pairs, count):
    # Freeze the deterministic order before any scores are computed.
    train = sorted(stem for (split, stem) in pairs if split == 'train')
    random.Random(SEED).shuffle(train)
    if len(train) < count:
        raise ValueError('not enough train samples')
    return train[:count]


def sample(archive, pair, meta, split, np, torch, Image, ImageOps):
    info = pair['images']
    published = meta[split, Path(info.filename).name]
    raw = archive.read(info)
    if hashlib.sha256(raw).hexdigest() != published['sha256']:
        raise ValueError('PPE image digest mismatch')
    labels = archive.read(pair['labels'])
    rows = yolo_rows(labels)
    if len(rows) != published['annotations']:
        raise ValueError('PPE image annotation count mismatch')
    with Image.open(BytesIO(raw)) as image:
        frame = ImageOps.exif_transpose(image).convert('RGB')
        w, h = frame.size
        if 'width' in published and (w,h) != (published['width'],published['height']):
            raise ValueError('PPE image dimensions mismatch')
        data = np.asarray(frame.resize((640,640),Image.Resampling.BILINEAR))
    pixels = torch.from_numpy(np.ascontiguousarray(data.transpose(2,0,1))).float().div(255)
    return pixels.unsqueeze(0), rows, ground_truth(labels,w,h)


def decode(logits, boxes, torch):
    scores, labels = logits.sigmoid().max(-1)
    scores, labels, boxes = scores[0], labels[0], boxes[0]
    valid = scores >= SCORE
    if not bool(torch.isfinite(scores).all()) or not bool(torch.isfinite(boxes).all()):
        raise ValueError('non-finite inference output')
    output = []
    for c, s, b in zip(labels[valid].tolist(),scores[valid].tolist(),boxes[valid].tolist()):
        x,y,w,h = b
        coords = [max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)]
        if coords[2] > coords[0] and coords[3] > coords[1]:
            output.append(dict(label=NAMES[c],score=s,xyxy=coords))
    return output


def evaluate(model, validation, ingest, torch):
    totals = {name:Counter() for name in NAMES}
    with torch.inference_mode():
        for stem in validation:
            x, _, truth = ingest('val',stem)
            pred = model(pixel_values=x)
            counts = score_image(truth,decode(pred.logits,pred.pred_boxes,torch))
            for name in NAMES:
                totals[name].update(counts[name])
    return {key: dict(**metrics(v['tp'],v['fp'],v['fn']),
                      small_tp=v['small_tp'],small_support=v['small_support'])
            for key,v in totals.items()}


def run(archive_path, model_dir, output, count, val_limit, *, fit_boxes=False):
    import numpy as np
    from PIL import Image, ImageOps
    import torch
    from safetensors.torch import save_file
    from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection

    if output.exists() or not output.parent.is_dir():
        raise ValueError('use a new output file under an existing directory')
    if sha(archive_path) != SHA256 or sha(model_dir/'model.safetensors') != MODEL_SHA:
        raise ValueError('expected exact publisher dataset and safetensors digests')
    cfg_bytes=(model_dir/'config.json').read_bytes()
    header=f'blob {len(cfg_bytes)}\0'.encode()
    if hashlib.sha1(header+cfg_bytes).hexdigest()!=CONFIG_BLOB:
        raise ValueError('unexpected upstream configuration')
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    cfg=RTDetrV2Config.from_pretrained(model_dir,local_files_only=True,
         id2label={0:'helmet',1:'vest'},label2id={'helmet':0,'vest':1},num_denoising=0)
    model=RTDetrV2ForObjectDetection.from_pretrained(model_dir,config=cfg,
         local_files_only=True,use_safetensors=True,ignore_mismatched_sizes=True)
    head={n:p for n,p in model.named_parameters() if 'class_embed' in n or 'enc_score_head' in n}
    if len(head)!=8:
        raise ValueError('unexpected set of classification tensors')
    geometry={n:p for n,p in model.named_parameters()
              if 'bbox_embed' in n or 'enc_bbox_head' in n} if fit_boxes else {}
    if fit_boxes and len(geometry)!=24:
        raise ValueError('unexpected set of localization tensors')
    for p in model.parameters():
        p.requires_grad_(False)
    trained_params={**head, **geometry}
    for p in trained_params.values():
        p.requires_grad_(True)
    # Keep backbone running statistics and all non-head weights fixed.
    model.eval()
    init={n:p.detach().clone() for n,p in trained_params.items()}
    groups=[{'params':list(head.values()),'lr':.001}]
    if geometry:
        groups.append({'params':list(geometry.values()),'lr':.0001})
    optimizer=torch.optim.AdamW(groups)
    losses=[]
    label_tally=Counter()
    with ZipFile(archive_path) as arc:
        pairs=zip_pairs(arc)
        meta=load_manifest(arc)
        train=select_train(pairs,count)
        validation=sorted(s for (split,s) in pairs if split=='val')
        if len(validation)!=200:
            raise ValueError('unexpected published validation denominator')
        validation=validation[:val_limit]
        def ingest(split,stem):
            return sample(arc,pairs[split,stem],meta,split,np,torch,Image,ImageOps)
        baseline=evaluate(model,validation,ingest,torch)
        print('Before fit: validation finished',file=sys.stderr,flush=True)
        for n,stem in enumerate(train,1):
            x,raw,_=ingest('train',stem)
            selected=[(int(c==2),a,b,w,h) for c,a,b,w,h in raw if c in (0,2)]
            label_tally.update(c for c,*_ in selected)
            targets=dict(class_labels=torch.tensor([r[0] for r in selected],dtype=torch.long),
                         boxes=torch.tensor([r[1:] for r in selected],dtype=torch.float32).reshape(-1,4))
            optimizer.zero_grad()
            loss=model(pixel_values=x,labels=[targets]).loss
            if not bool(torch.isfinite(loss)):
                raise ValueError('non-finite optimization loss')
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            if n%20==0:
                print(f'Completed {n}/{count} train images',file=sys.stderr,flush=True)
        updated=sum(not torch.equal(init[n], v.detach()) for n,v in head.items())
        geometry_updated=sum(not torch.equal(init[n], v.detach()) for n,v in geometry.items())
        if updated!=len(head) or (fit_boxes and not geometry_updated):
            raise ValueError('expected classification/localization tensors did not update')
        trained=evaluate(model,validation,ingest,torch)
    if any(not bool(torch.isfinite(t).all()) for t in trained_params.values()):
        raise ValueError('non-finite fitted head tensor')
    save_file({n:v.detach().cpu().clone() for n,v in trained_params.items()},output)
    result = dict(schema_version=1,dataset_sha256=SHA256,publisher_model_sha256=MODEL_SHA,
                upstream_revision=UPSTREAM,head_sha256=sha(output),
                train_images=count,updates=count,validation_images=len(validation),
                train_boxes=dict(helmet=label_tally[0],vest=label_tally[1]),head_tensors_updated=updated,
                seed=SEED,confidence=SCORE,matching_iou=.5,before=baseline,after=trained,
                mean_training_loss=sum(losses)/len(losses),field_holdout=False)
    if fit_boxes:
        result.update(fit_mode='classification_and_localization_heads',
                      geometry_tensors=len(geometry),geometry_tensors_updated=geometry_updated)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','model-dir','output'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--smoke', action='store_true', help='use 2 training and 2 validation images only')
    p.add_argument('--fit-boxes', action='store_true',
                   help='also fit the localization heads on a fixed 400-image train subset')
    a=p.parse_args(argv)
    train_count=2 if a.smoke else JOINT_LIMIT if a.fit_boxes else TRAIN_LIMIT
    report=run(a.archive,a.model_dir,a.output,train_count,2 if a.smoke else 200,
               fit_boxes=a.fit_boxes)
    print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
