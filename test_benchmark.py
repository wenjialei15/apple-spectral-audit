import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmark import BANDS, CAPS, DUPLICATE_RMS, FOLDS, evaluate, groups_for, threshold


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path('data/spectra.json').read_bytes())
        cls.report = json.loads(Path('docs/audit.json').read_bytes())

    def test_source_counts_and_grid(self):
        records = self.data['records']
        self.assertEqual(Counter(row['instrument'] for row in records), {'hyper': 143, 'point': 133})
        self.assertEqual(len({row['id'] for row in records}), 276)
        self.assertEqual(self.data['grid_nm'], list(range(440, 781)))
        reflectance = np.array([row['reflectance'] for row in records])
        self.assertEqual(reflectance.shape, (276, 341))
        self.assertTrue(np.isfinite(reflectance).all())

    def test_group_constraints(self):
        for instrument, result in self.report['instruments'].items():
            with self.subTest(instrument=instrument):
                source_rows = [row for row in self.data['records'] if row['instrument'] == instrument]
                values = np.asarray([row['reflectance'] for row in source_rows])
                keep, blocks, conflict = groups_for(source_rows, values)
                records = result['records']
                self.assertEqual([source_rows[i]['id'] for i in keep], [row['id'] for row in records])
                self.assertEqual(blocks, [row['group'] for row in records])
                self.assertEqual(conflict, result['conflicting_records_removed'])
                self.assertEqual(len({source_rows[i]['fingerprint'] for i in keep}), len(records))
                folds = defaultdict(set)
                for row in records:
                    folds[row['group']].add(row['fold'])
                self.assertTrue(all(len(numbers) == 1 for numbers in folds.values()))
                spectra = values[keep]
                for index, spectrum in enumerate(spectra):
                    distances = np.mean((spectra[:index] - spectrum) ** 2, axis=1)
                    for other in np.flatnonzero(distances <= DUPLICATE_RMS ** 2):
                        self.assertEqual(records[index]['fold'], records[other]['fold'])

    def test_ties_respect_cutoff(self):
        scores = np.array([0.3, 0.9, 1.2, 0.9, -0.2])
        self.assertEqual(threshold(scores, 0), 1.2)
        self.assertEqual(threshold(scores, 20), 0.9)
        self.assertEqual(int((scores > threshold(scores, 40)).sum()), 1)

    def test_error_counts_and_cutoffs(self):
        for instrument in self.report['instruments'].values():
            records = instrument['records']
            for model in BANDS:
                audits = instrument['checks'][model]
                self.assertEqual(len(audits), FOLDS)
                for cap in CAPS:
                    key = str(cap)
                    result = instrument['operating_points'][key]['models'][model]
                    for audit in audits:
                        calibration_fold = audit['fold'] % FOLDS + 1
                        negatives = sum(row['fold'] == calibration_fold and not row['damaged'] for row in records)
                        self.assertEqual(negatives, audit['calibration_healthy'])
                        self.assertLessEqual(audit['cutoffs'][key]['false_positives'], negatives * cap // 100)
                    confusion = Counter()
                    for row in records:
                        audit = audits[row['fold'] - 1]
                        classified = row['scores'][model] > audit['cutoffs'][key]['threshold']
                        self.assertEqual(classified, row['decisions'][model][key])
                        confusion[(row['damaged'], classified)] += 1
                    for status, count in zip(('tp', 'tn', 'fp', 'fn'), ((True, True), (False, False), (False, True), (True, False))):
                        self.assertEqual(confusion[count], result[status])

    def test_paired_counts_and_reproducible_artifact(self):
        expected = {'hyper': (4, 3, 11, 11), 'point': (27, 12, 7, 13)}
        recreated = evaluate(self.data)
        serialized = Path('docs/audit.json').read_bytes().rstrip(b'\n')
        self.assertEqual(Path('docs/data.js').read_bytes(), b'window.APPLE_AUDIT = ' + serialized + b';\n')
        for name, instrument in self.report['instruments'].items():
            operating = instrument['operating_points']['10']
            vis6, nir6 = operating['models']['vis6'], operating['models']['nir6']
            self.assertEqual((vis6['fn'], nir6['fn'], vis6['fp'], nir6['fp']), expected[name])
            actual = recreated['instruments'][name]
            self.assertEqual(instrument['operating_points'], actual['operating_points'])
            for old, new in zip(instrument['records'], actual['records']):
                for model in BANDS:
                    self.assertAlmostEqual(old['scores'][model], new['scores'][model], places=7)
                for field in ('id', 'group', 'fold', 'decisions', 'reflectance'):
                    self.assertEqual(old[field], new[field])
            for key in map(str, CAPS):
                result = instrument['operating_points'][key]
                for reference, pair in result['paired'].items():
                    before = result['models'][reference]['fn']
                    after = result['models']['nir6']['fn']
                    self.assertEqual(pair['harmed'] - pair['rescued'], after - before)


if __name__ == '__main__':
    unittest.main()
