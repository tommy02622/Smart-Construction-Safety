import unittest
from src.opening_review import review, unflip, runner_up
import numpy as np
from src.mine_review_frames import reason, shortlist

A = dict(class_id=15, xyxy=[.125,.25,.5,.75], score=.8)
B = unflip({**A, "score":.4})


class ReviewTest(unittest.TestCase):
    def test_runner_up_requires_close_cover_and_restores_mirror(self):
        raw = np.zeros((1,54,4))
        raw[0,:4,:] = np.array([.25,.5,.25,.5])[:,None]
        raw[0,18,:] = [.30,.30,.90,.30]
        raw[0,19,:] = [.28,.28,.25,.24]
        rows = runner_up(raw, (0,0,640,640), .25, True)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["xyxy"],[.625,.25,.875,.75])
        self.assertFalse(runner_up(raw, (0,0,640,640), .29))

    def test_same_object(self):
        accepted, pending = review([A], [B])
        self.assertEqual(accepted, [{**A, 'score':.4}])
        self.assertFalse(pending)

    def test_defer_not_delete(self):
        for c in [12,14]:
            cover = dict(A, class_id=c)
            accepted, pending = review([A,cover], [B])
            self.assertFalse(accepted)
            self.assertEqual(pending[0]['reason'],'cover_conflict')
            self.assertEqual(reason([A,cover], .8),'cover_conflict')

    def test_one_match_only(self):
        accepted, pending = review([A,A], [B])
        self.assertEqual((len(accepted), len(pending)),(1,1))
        self.assertEqual(review([], [B])[1][0]['reason'],'mirror_only')
        self.assertEqual(review([A], [A])[0],[])

    def test_sampler_prioritizes_conflicts_and_retains_control(self):
        rows = [dict(frame=i, reason=k, peak=s) for i,k,s in [
            (1,'weak_signal',.23),(4,'cover_conflict',.6),(6,'control',0),
            (45,'weak_signal',.15),(64,'weak_signal',.2),(99,'control',0)]]
        self.assertEqual([r['frame'] for r in shortlist(rows,1,30)],[4,64,99])
        self.assertEqual(reason([], .26),'other_class_won')
        self.assertEqual(reason([], .01),'control')
