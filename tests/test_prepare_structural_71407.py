import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr

from src import prepare_structural_71407 as prep


def document(site, clip, classes=('SO-06',)):
    return {'Raw_Data_Info.': {'Location_ID': site, 'Raw_data_ID': clip,
                               'Resolution': '100, 200', 'GPS': 'not-for-output'},
            'Learning_Data_Info.': {'Annotations': [
                {'class_ID': cls, 'type': 'polygon', 'value': [10, 20, 60, 20, 60, 120]}
                for cls in classes]}}


class StructuralIngestTests(unittest.TestCase):
    mapping = {'SO-06': 13}

    def test_only_mapped_objects_are_converted(self):
        doc = document('005', 'x', ('SO-06', 'N-02', 'SO-07'))
        site, out = prep.convert(doc, 'sample/1', self.mapping, 'pixels')
        self.assertEqual(site, '5')
        self.assertEqual(out, {'frame': 'sample/1', 'objects': [
            {'class_id': 13, 'xyxy': [.1, .1, .6, .6]}]})

    def test_scene_codes_cannot_be_mapped(self):
        with self.assertRaisesRegex(ValueError, 'static objects'):
            prep.checked_map({'N-02': 13})

    def test_coordinate_mismatch_or_mapped_bbox_stops_run(self):
        with self.assertRaisesRegex(ValueError, 'outside image'):
            prep.convert(document(1, 'x'), 'sample/1', self.mapping, 'normalized')
        doc = document(1, 'x')
        doc['Learning_Data_Info.']['Annotations'][0]['type'] = 'bbox'
        with self.assertRaisesRegex(ValueError, 'requires schema review'):
            prep.convert(doc, 'sample/1', self.mapping, 'pixels')

    def local(self, tmp, locations, clips):
        root = Path(tmp).resolve()
        items = []
        for idx,(loc,clip) in enumerate(zip(locations,clips)):
            label = f'{idx}.json'
            (root/label).write_text(json.dumps(document(loc,clip)), encoding='utf-8')
            items.append({'frame': f'sample/{idx}', 'label_path': label, 'fully_reviewed': True})
        return root,items

    def test_location_split_and_conflicting_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,items = self.local(tmp,[1, '001', 2],['a','a','b'])
            split = prep.split(root,items,self.mapping,'pixels',[2])
            self.assertEqual([x['frame'] for x in split['train']], ['sample/0','sample/1'])
            self.assertEqual([x['frame'] for x in split['holdout']], ['sample/2'])
            root,items = self.local(tmp,[1,2],['same','same'])
            with self.assertRaisesRegex(ValueError, 'conflicting'):
                prep.split(root,items,self.mapping,'pixels',[2])

    def test_unreviewed_paths_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,items = self.local(tmp,[1,2],['a','b'])
            items[1]['fully_reviewed'] = False
            with self.assertRaisesRegex(ValueError, 'fully reviewed'):
                prep.split(root,items,self.mapping,'pixels',[2])
            items[1]['fully_reviewed'] = True
            items[1]['label_path'] = '../../not-authorized.json'
            with self.assertRaisesRegex(ValueError, 'relative path'):
                prep.split(root,items,self.mapping,'pixels',[2])

    def test_cli_output_roundtrips_into_existing_evaluator(self):
        from src.evaluate_hazards import read_records
        with tempfile.TemporaryDirectory() as tmp:
            root,items = self.local(tmp,[1,2],['a','b'])
            (root/'manifest.jsonl').write_text('\n'.join(map(json.dumps,items)),encoding='utf-8')
            (root/'map.json').write_text(json.dumps(self.mapping),encoding='utf-8')
            out=io.StringIO()
            with redirect_stdout(out):
                prep.main(['--label-root',str(root),'--reviewed-manifest',str(root/'manifest.jsonl'),
                           '--class-map',str(root/'map.json'),'--coordinates','pixels',
                           '--holdout-location','2','--emit','holdout'])
            self.assertEqual(list(read_records(io.StringIO(out.getvalue()),predictions=False)),['sample/1'])


if __name__ == '__main__':
    unittest.main()
