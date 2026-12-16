"""Geometry and duplicate controls for the PPE size diagnosis."""
import unittest

from src.score_ppe_scale import fuse, remap, tiles


class PpeScaleTests(unittest.TestCase):
    def test_fixed_corner_tiles_cover_entire_frame(self):
        self.assertEqual(tiles(100,80), ((0,0,65,52), (35,0,100,52),
                                         (0,28,65,80), (35,28,100,80)))

    def test_tiny_full_image_not_replayed(self):
        self.assertEqual(tiles(2,2), ())

    def test_tile_box_maps_back_to_original_coordinates(self):
        hit = dict(label='helmet', score=.8, xyxy=[0.,.25,1.,.75])
        self.assertEqual(remap(hit, (20,40,80,120),100,200),
                         dict(label='helmet',score=.8,xyxy=[.2,.3,.8,.5]))
        self.assertEqual(hit['xyxy'], [0.,.25,1.,.75])

    def test_cross_tile_duplicates_are_class_local(self):
        old = dict(label='helmet',score=.6,xyxy=[.1,.1,.3,.3])
        best = dict(old,score=.9)
        other = dict(old,label='vest')
        distinct = dict(old,xyxy=[.6,.6,.8,.8])
        self.assertEqual(fuse([old,best,other,distinct]), [best,other,distinct])

    def test_equal_score_preserves_full_frame_preference(self):
        full = dict(label='helmet',score=.6,xyxy=[.1,.1,.3,.3])
        tile = dict(full,xyxy=[.11,.11,.3,.3])
        self.assertEqual(fuse([full,tile]), [full])
