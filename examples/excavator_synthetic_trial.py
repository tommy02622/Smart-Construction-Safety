from src import compare_excavator as ex
import cv2,numpy as np,json
fps=30
tr=ex.SingleTrack(fps)
rows=[]
for i in range(1,81):
    center=85 if i<41 else 105
    m=np.zeros((150,300),np.uint8)
    cv2.ellipse(m,(center,75),(34,23),0,0,360,1,-1)
    if i%2==0: cv2.line(m,(center,75),(center+95,75),1,1)
    n=0 if i in (31,32) else (2 if i==68 else 1)
    rows.append(ex.row_for(m if n==1 else None,np.array([15,25,205,125]),tr,cv2,i,fps,n))
stationary=ex.summarize(rows[:30])
motion=[r for r in rows[40:65]]
near=next(r for r in motion if r['stabilized_px'] and abs(r['stabilized_px'][0]-105)<=2)
report=dict(control='synthetic ellipse, alternating thin tendril, 20 px center step at frame 41',
            stationary=stationary,full=ex.summarize(rows),
            within_2px_after_step_ms=round((near['frame']-41)*1000/fps,2),
            first_observed_after_dropout_frame=next(r['frame'] for r in rows[32:] if r['track']!='UNKNOWN'),
            at_dropout=[rows[i-1]['track'] for i in (31,32,33,34)],
            at_ambiguous=[rows[i-1]['track'] for i in (68,69,70)])
print(json.dumps(report,indent=2))
