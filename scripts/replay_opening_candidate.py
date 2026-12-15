"""Offline single-prompt Grounding DINO diagnostic (no safety use)."""
import hashlib
import io
import json
from pathlib import Path
import re
import sys

PROMPT = "uncovered hole in the floor."
BOX_THRESHOLD = .40
TEXT_THRESHOLD = .30
WEIGHT_SHA256 = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"

def main():
    from PIL import Image
    ckpt, manifests, image_dir = map(Path, sys.argv[1:])
    with (ckpt / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=WEIGHT_SHA256:
            raise ValueError("unexpected model SHA-256")
    image_dir = image_dir.resolve(strict=True)
    images = {}
    for item in json.loads(manifests.read_text())["images"]:
        path = (image_dir / item["file"]).resolve(strict=True)
        if path.parent != image_dir or not re.fullmatch(r"[a-zA-Z0-9_.-]+",path.name):
            raise ValueError("invalid image path")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"] or item["id"] in images:
            raise ValueError("unexpected image SHA-256 or duplicate ID")
        images[item["id"]] = (item["sha256"], Image.open(io.BytesIO(data)).convert("RGB"))
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(ckpt, trust_remote_code=False, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        ckpt, use_safetensors=True, trust_remote_code=False, local_files_only=True,
    ).eval()
    predictions = {}
    for key, (digest, image) in images.items():
        pack = processor(images=image, text=PROMPT, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**pack)
        out, = processor.post_process_grounded_object_detection(
            outputs, pack.input_ids, threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD, target_sizes=[(image.height,image.width)]
        )
        detections=[]
        for box, score, label in zip(out["boxes"].tolist(),out["scores"].tolist(),out["text_labels"],strict=True):
            limits=(image.width,image.height)*2
            xyxy=[min(1.,max(0.,v/d)) for v,d in zip(box,limits,strict=True)]
            if xyxy[0]<xyxy[2] and xyxy[1]<xyxy[3]:
                detections.append({"class_id":15,"xyxy":xyxy,"score":score,"text":label})
        predictions[key]={"source_sha256":digest,"detections":detections}
    print(json.dumps(dict(model_sha256=WEIGHT_SHA256,revision=REVISION,
                          prompt=PROMPT,box_threshold=BOX_THRESHOLD,
                          text_threshold=TEXT_THRESHOLD,images=predictions),allow_nan=False,indent=2))

if __name__=="__main__": main()
