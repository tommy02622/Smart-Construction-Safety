"""Draw review and labeled boxes in a standalone local HTML report."""
import argparse
import base64
import html
import json
from pathlib import Path

from .opening_review import experiment
from .replay_structural_images import checked_image


def render(manifest, root):
    import cv2
    result = experiment(manifest, root, 2)
    sections = []
    for item in manifest["images"]:
        frame = checked_image(root, item, cv2)
        ok, image = cv2.imencode(".jpg", frame)
        if not ok:
            raise ValueError("cannot encode input")
        ident = item["id"]
        before = result["baseline"]["images"][ident]
        after = result["two_view"]["images"][ident]
        diag = after["diagnostics"]
        boxes = []
        def draw(coords, color, width):
            x,y,x2,y2 = coords
            boxes.append(f'<rect x="{x*100}%" y="{y*100}%" width="{(x2-x)*100}%" '
                         f'height="{(y2-y)*100}%" stroke="{color}" fill="none" stroke-width="{width}"/>')
        for box in item.get("boxes", []):
            draw(box, "#5cfff2", 6)
        for hit in before["predictions"]:
            draw(hit["xyxy"], "#ff5269", 4)
        for hit in diag["review"]:
            draw(hit["xyxy"], "#ffd124", 2)
        details = " · ".join(f'{r["reason"]} {r["score"]:.3f}' for r in diag["review"])
        sections.append(f"""<article><h2>{html.escape(ident)}</h2>
        <div><img alt="검토 원본" src="data:image/jpeg;base64,{base64.b64encode(image).decode()}">
        <svg width="100%" height="100%">{''.join(boxes)}</svg></div>
        <p>기존 검출 {len(before['predictions'])}건 · 양쪽 일치 {len(after['predictions'])}건 · 검토 {len(diag['review'])}건</p>
        <code>{html.escape(details or diag['state'])}</code></article>""")
    return """<!doctype html><html lang=ko><meta charset=utf-8>
    <meta name=viewport content="width=device-width,initial-scale=1">
    <title>개구부 검출 검토</title><style>
    body{background:#101a2b;color:white;font:16px/1.6 system-ui;margin:4vw}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:24px}
    article{background:#1d2c44;padding:20px;border-radius:18px}
    div{position:relative}img{display:block;width:100%}svg{position:absolute;inset:0}
    code{color:#ffd124}h2{margin-top:0}</style>
    <h1>개구부 검출 검토</h1><p>하늘색은 정답, 빨강은 기존 검출, 노랑은 검토 후보입니다.
    검출이 없어도 안전을 의미하지 않습니다.</p><main>""" + "".join(sections) + "</main></html>"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("docs/argus_opening_replay.json"))
    p.add_argument("--output", type=Path, required=True, help="private new HTML file; embeds images")
    args = p.parse_args()
    page = render(json.loads(args.manifest.read_bytes()), args.images)
    with args.output.open("x", encoding="utf8") as handle:
        handle.write(page)
