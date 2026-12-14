import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from src import evaluate_hazards as evaluation


class EvaluationTests(unittest.TestCase):
    truth = '''{"frame":"a","objects":[{"class_id":15,"xyxy":[0,0,1,1]}]}
{"frame":"b","objects":[]}'''
    preds = '''{"frame":"a","predictions":[
{"class_id":15,"xyxy":[0,0,1,1],"score":0.9},
{"class_id":15,"xyxy":[0,0,1,1],"score":0.8},
{"class_id":11,"xyxy":[0,0,1,1],"score":0.1}]}
{"frame":"b","predictions":[]}'''.replace('[\n', '[').replace(',\n', ',')

    def cli(self, truth, preds, *extra, bound=False):
        out, err = io.StringIO(), io.StringIO()
        files = {'truth': truth, 'preds': preds}
        with patch.object(Path, 'open', lambda path, **kw: io.StringIO(files[str(path)])):
            if not bound:
                extra = (*extra, '--unbound-fixture')
            code = evaluation.main(['--truth', 'truth', '--predictions', 'preds', *extra],
                                   stdout=out, stderr=err)
        return code, out.getvalue(), err.getvalue()

    def bound_rows(self, data, source, model=None):
        rows = []
        for index, line in enumerate(data.splitlines(), 1):
            row = json.loads(line)
            row.update(source_sha256=source * 64, source_frame=index)
            if model:
                row['model_sha256'] = model * 64
            rows.append(json.dumps(row))
        return '\n'.join(rows)

    def test_labeled_media_is_bound_to_the_trace(self):
        truth = self.bound_rows(self.truth, 'a')
        preds = self.bound_rows(self.preds, 'a', 'c')
        code, out, err = self.cli(truth, preds, bound=True)
        self.assertEqual((code, err), (0, ''))
        self.assertTrue(json.loads(out)['source_bound'])
        self.assertEqual(json.loads(out)['model_sha256'], 'c' * 64)

    def test_same_frame_ids_in_different_clips_are_rejected(self):
        truth = self.bound_rows(self.truth, 'a')
        preds = self.bound_rows(self.preds, 'b', 'c')
        code, out, err = self.cli(truth, preds, bound=True)
        self.assertEqual((code, out), (2, ''))
        self.assertIn('source media or frame mismatch', err)

    def test_missing_provenance_is_rejected_by_default(self):
        code, out, err = self.cli(self.truth, self.preds, bound=True)
        self.assertEqual((code, out), (2, ''))
        self.assertIn('source_sha256', err)

    def test_source_frame_alias_and_wrong_offset_are_rejected(self):
        truth = self.bound_rows(self.truth, 'a')
        preds = self.bound_rows(self.preds, 'a', 'c')
        for index, error in [(1, 'repeats'), (3, 'mismatch')]:
            altered = preds.replace('"source_frame": 2', f'"source_frame": {index}')
            code, out, err = self.cli(truth, altered, bound=True)
            self.assertEqual((code, out), (2, ''))
            self.assertIn(error, err)

    def test_mixed_models_are_rejected(self):
        truth = self.bound_rows(self.truth, 'a')
        preds = self.bound_rows(self.preds, 'a', 'c').replace('c' * 64, 'd' * 64, 1)
        code, out, err = self.cli(truth, preds, bound=True)
        self.assertEqual((code, out), (2, ''))
        self.assertIn('one model', err)

    def test_cli_counts_duplicate_detection_and_filters_score(self):
        code, out, err = self.cli(self.truth, self.preds)
        self.assertEqual((code, err), (0, ''))
        result = json.loads(out)
        self.assertEqual(result['micro'],
                         dict(tp=1, fp=1, fn=0, support=1, precision=.5, recall=1))
        self.assertFalse(result['source_bound'])
        self.assertIsNone(result['classes']['railing_missing']['recall'])

    def test_bad_iou_does_not_match(self):
        _, out, _ = self.cli(self.truth, self.preds.replace('[0,0,1,1]', '[0,0,0.1,0.1]'))
        self.assertEqual(json.loads(out)['micro']['fn'], 1)

    def test_class_mismatch_is_not_match(self):
        _, out, _ = self.cli(self.truth, self.preds.replace('class_id":15', 'class_id":14'))
        self.assertEqual(json.loads(out)['micro']['fp'], 2)
        self.assertEqual(json.loads(out)['micro']['fn'], 1)

    def test_missing_frame_is_not_assumed_negative(self):
        code, _, err = self.cli(self.truth, self.preds.splitlines()[0])
        self.assertEqual(code, 2)
        self.assertIn('1 missing', err)

    def test_invalid_box_and_threshold_are_rejected(self):
        code, _, err = self.cli(self.truth.replace('[0,0,1,1]', '[0,0,0,1]'), self.preds)
        self.assertEqual(code, 2)
        self.assertIn('positive area', err)
        code, _, err = self.cli(self.truth, self.preds, '--iou', 'nan')
        self.assertEqual(code, 2)
        self.assertIn('--iou', err)

    def test_duplicate_frame_is_rejected(self):
        code, _, err = self.cli(self.truth + '\n' + self.truth, self.preds)
        self.assertEqual(code, 2)
        self.assertIn('unique', err)


if __name__ == '__main__':
    unittest.main()
