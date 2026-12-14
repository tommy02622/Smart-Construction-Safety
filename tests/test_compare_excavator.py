import unittest

import cv2
import numpy as np

from src import compare_excavator as exc


def synthetic(point=85, spike=False):
    mask=np.zeros((150,300),dtype=np.uint8)
    cv2.ellipse(mask,(point,75),(34,23),0,0,360,1,-1)
    if spike:
        cv2.line(mask,(point,75),(point+95,75),1,1)
    return mask


class ExcavatorTests(unittest.TestCase):
    def test_prototypes_letterbox_and_box_clip(self):
        proto=np.ones((32,160,160),dtype=np.float32)
        weights=np.r_[1.,np.zeros(31)].astype(np.float32)
        result=exc.mask_from_prototypes(proto,weights,[80,240,400,400],(0,160,640,320),(160,320),cv2)
        self.assertEqual(result.shape,(160,320))
        self.assertGreater(int(result.sum()),5000)
        self.assertEqual(result[:40].sum(),0)
        self.assertEqual(result[:,:40].sum(),0)
        self.assertEqual(result[:,200:].sum(),0)
        zeros=exc.mask_from_prototypes(proto,-weights,[80,240,400,400],(0,160,640,320),(160,320),cv2)
        self.assertFalse(zeros.any())

    def test_detector_keeps_exact_class3_coefficient_row(self):
        raw=np.zeros((1,54,8400),dtype=np.float32)
        raw[0,:4,0]=np.array([320,320,100,100])/640
        raw[0,7,0]=.8
        raw[0,22:,0]=np.arange(32)
        raw[0,:4,7]=np.array([321,320,100,100])/640
        raw[0,7,7]=.7
        raw[0,:4,8]=np.array([90,90,20,20])/640
        raw[0,9,8]=.99
        b,score,c=exc.excavator_candidates(raw)[0]
        self.assertEqual(len(exc.excavator_candidates(raw)),1)
        np.testing.assert_equal(b,[270,270,370,370])
        np.testing.assert_equal(c,np.arange(32))
        self.assertAlmostEqual(score,.8)

    def test_robust_proxy_rejects_thin_spike_and_lag_is_real(self):
        base=synthetic();spike=synthetic(spike=True)
        self.assertGreater(exc.legacy_circle(spike,cv2)[2]-exc.legacy_circle(base,cv2)[2],35)
        self.assertLess(abs(exc.robust_circle(spike,cv2)[2]-exc.robust_circle(base,cv2)[2]),2)
        tr=exc.SingleTrack(30)
        box=np.array([0,0,160,120])
        for _ in range(5):
            tr.step(np.array([85.,75.,54.]),box)
        result,_=tr.step(np.array([105.,75.,54.]),box)
        self.assertGreater(result[0],85)
        self.assertLess(result[0],105)

    def test_unknown_clears_stale_circle_and_reconfirmation_required(self):
        tr=exc.SingleTrack(30)
        box=np.array([0,0,160,120])
        mask=synthetic()
        self.assertEqual(exc.compare(mask,box,tr,cv2)[2],'reacquiring')
        self.assertEqual(exc.compare(mask,box,tr,cv2)[2],'observed')
        self.assertEqual(exc.compare(None,None,tr,cv2,0),(None,None,'not_detected'))
        self.assertEqual(exc.compare(mask,box,tr,cv2)[2],'reacquiring')
        self.assertEqual(exc.compare(None,None,tr,cv2,2),(None,None,'ambiguous'))
        self.assertEqual(exc.compare(mask,box,tr,cv2)[2],'reacquiring')

    def test_paired_jitter_does_not_bridge_missing_frames(self):
        box=np.array([0,0,160,120]);tr=exc.SingleTrack(30)
        rows=[]
        for i,n in enumerate([1,1,1,0,1,1,1],1):
            rows.append(exc.row_for(synthetic(),box,tr,cv2,i,30,n))
        result=exc.summarize(rows)
        self.assertEqual(result['paired_adjacent'],2)
        self.assertEqual(result['unknown'],3)


if __name__ == '__main__':
    unittest.main()
