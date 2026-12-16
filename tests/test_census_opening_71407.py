from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from src.census_opening_71407 import census, main


def label(scenario='N-03', loc=9, clip='private-recording', frame='private-frame',
          kind='polygon', coords=None, lead=True):
    targets = [{'class_ID': 'DO-03', 'type': kind,
                'value': [1, 2, 3, 2, 3, 8, 1, 8] if coords is None else coords}] if lead else []
    return {
        'Raw_Data_Info.': {'Situation_ID': scenario, 'Location_ID': loc,
                           'Raw_data_ID': clip, 'Resolution': '1920, 1080', 'GPS': 'private-gps'},
        'Source_Data_Info.': {'Source_Data': frame},
        'Learning_Data_Info.': {'Annotations': targets + [
            {'class_ID': 'SO-07', 'type': 'polygon'}, {'class_ID': scenario, 'type': 'bbox'}]},
    }


class CensusTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def archive(self, name, *docs):
        path = self.root / (name + '.zip')
        with ZipFile(path, 'w') as z:
            for i, v in enumerate(docs):
                z.writestr(f'nested/{i}.JSON', json.dumps(v))
        return path

    def test_counts_domain_instances_not_scenario_or_cover_and_does_not_export_ids(self):
        train = self.archive('train', label(), label(frame='other', lead=False))
        val = self.archive('val', label(frame='eval', loc='009', kind='bbox', coords=[1, 2, 3, 4]))
        out = census({'487826': train, '488052': val})
        a, b = out['selected_shards']
        self.assertEqual((a['label_frames'], a['candidate_frames'], a['candidate_instances']), (2, 1, 1))
        self.assertEqual(a['geometry'], {'polygon_plausible': 1})
        self.assertEqual(b['geometry'], {'bbox_four_numbers_unverified_convention': 1})
        self.assertEqual(a['coannotated_candidate_frames'], {'SO-07': 1})
        self.assertEqual((out['location_overlap'], out['recording_overlap']), (1, 1))
        self.assertEqual(out['verified_opening_boxes'], 0)
        self.assertEqual(a['paired_image_file_key'], '487713')
        self.assertNotIn('private', json.dumps(out))

    def test_invalid_polygon_retained_as_lead_for_review(self):
        path = self.archive('invalid', label(coords=[0, 0, 0, 2, 0, 7]))
        a = census({'487826': path})['selected_shards'][0]
        self.assertEqual(a['geometry'], {'polygon_invalid': 1})
        self.assertEqual(a['candidate_instances'], 1)

    def test_duplicate_frame_and_clip_site_conflict(self):
        for v, msg in [(label(), 'duplicate source frame'),
                       (label(loc=8, frame='distinct'), 'conflicting locations')]:
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, msg):
                census({'487826': self.archive('same', label(), v)})

    def test_wrong_scenario_and_ambiguous_schema_rejected(self):
        with self.assertRaisesRegex(ValueError, 'scenario'):
            census({'487827': self.archive('wrong', label())})
        doc = label()
        doc['Raw_Data_Info'] = doc['Raw_Data_Info.']
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            census({'487826': self.archive('wrong2', doc)})

    def test_archive_never_extracts_and_rejects_nonlabel_and_traversal_members(self):
        for name in ('x.jpg', '../x.json', 'nested\\x.json'):
            path = self.root/'bad.zip'
            with ZipFile(path,'w') as z:
                z.writestr(name,'{}')
            with self.subTest(name=name), self.assertRaises(ValueError):
                census({'487826':path})
        self.assertFalse((self.root.parent/'x.json').exists())

    def test_cli_uses_only_allowlisted_label_files_and_stdout_is_json(self):
        path = self.archive('sample', label())
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main(['--shard', f'487826={path}']), 0)
        self.assertEqual(json.loads(out.getvalue())['distinct_candidate_locations'], 1)
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            self.assertEqual(main(['--shard', f'487713={path}']), 2)
        self.assertEqual(out.getvalue(), '')
        self.assertIn('allowlisted', err.getvalue())
