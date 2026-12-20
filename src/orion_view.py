"""Render the video-frame audit in a standalone local HTML file."""

import base64
import json
import sys
from pathlib import Path

TEMPLATE = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Orion O6 · 변환 전후 비교</title>
<style>
*{box-sizing:border-box}body{background:#0e151d;color:#eef3f7;font:16px/1.65 'Malgun Gothic',sans-serif;word-break:keep-all;margin:auto;max-width:1470px;padding:3vw}small{color:#54e7c0;letter-spacing:2px}h1{margin:12px 0;font-size:clamp(22px,3vw,36px)}p{color:#c5d1dc}section{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:18px 0}article{background:#1c2936;padding:12px;border-radius:12px}svg{width:100%;display:block;margin-top:12px}b{color:#80e5ca}label{display:inline-block;padding:4px 16px 4px 0}input{accent-color:#67e5cf}footer{margin-top:22px;padding-top:18px;border-top:1px solid #43505a;font-size:14px;color:#98b2c3} @media(max-width:850px){section{grid-template-columns:1fr}}
</style><small>ORION O6 &nbsp; / &nbsp; X2 SIMULATOR</small>
<h1>변환 후 트럭 박스가 사라진 이유를 살펴봅니다</h1>
<p>영상 첫 프레임 · 왼쪽 트럭의 ONNX 점수는 0.253으로 검출 기준 0.25에 가까웠습니다. CIX에서는 이 위치에 기준을 넘는 트럭 박스가 없습니다.</p>
<div id="controls"></div><section><article>ONNX · PC 원본<svg viewBox="0 0 960 540"></svg></article><article>CIX · X2 시뮬레이션<svg viewBox="0 0 960 540"></svg></article></section>
<b>굴착기 팔 부근을 확인하세요.</b><p>굴착기 팔을 따로 둘러싼 박스가 변환 후 사라졌습니다. 사람 표시를 켜면 두 모델 모두 버킷 부근에 사람 박스를 표시합니다. 오탐으로 보이는 사례입니다. 이 장면에는 전체 정답 라벨이 없습니다.</p>
<footer>영상에는 Veo 표시가 있습니다. 사진 6장과 이 장면에서 ONNX 박스 33개 중 31개가 같은 클래스에서 IoU 0.50 이상으로 대응했습니다. 이 수치로 현장 정확도나 실시간 성능을 판단할 수 없습니다.</footer>
<script>
const audit=__AUDIT__, image='data:image/jpeg;base64,__IMAGE__',names={excavator:['굴착기','#4bf8c1'],dump_truck:['트럭','#ffbe64'],person:['사람','#ff7ea6'],helmet:['안전모','#7ac9ff'],vest:['조끼','#fff278']};
const items=Object.values(audit).map(m=>m.cases[2].classes),controls=document.querySelector('#controls')
for(const [key,[name,color]] of Object.entries(names)){
 controls.innerHTML+='<label style="color:'+color+'"><input id="'+key+'" type="checkbox" '+(['excavator','dump_truck'].includes(key)?'checked':'')+'>'+name+'</label>'
}
function draw(){document.querySelectorAll('svg').forEach((svg,i)=>{
 let html='<image href="'+image+'" width="960" height="540"/>'
 for(const classes of items)for(const [k,v] of Object.entries(classes)){
 if(!document.getElementById(k).checked)continue
 for(const hit of v[i?'cix':'onnx']){
 const [x,y,u,b]=hit.box.map((a,j)=>a*(j%2?540:960)),[name,c]=names[k]
 const textY=y<34?Math.min(532,b-6):y-7
 html+='<rect x="'+x+'" y="'+y+'" width="'+(u-x)+'" height="'+(b-y)+'" stroke="'+c+'" stroke-width="3" fill="none"/><text x="'+x+'" y="'+textY+'" font-size="21" font-weight="bold" stroke="#111920" stroke-width="5" paint-order="stroke" fill="'+c+'">'+name+' '+hit.score.toFixed(3)+'</text>'
 }}
 svg.innerHTML=html})}
controls.onchange=draw;draw()
</script></html>"""


def render(root):
    data = json.loads((root / "parity.json").read_bytes())
    img = base64.b64encode((root / "first.jpg").read_bytes()).decode()
    body = TEMPLATE.replace("__AUDIT__", json.dumps(data).replace("</", "<\\/")).replace(
        "__IMAGE__", img
    )
    (root / "compare.html").write_text(body, encoding="utf8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
