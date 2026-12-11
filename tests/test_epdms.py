import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'great_lakes'))

from aggregate import retained
from epdms import SUBSCORES, epdms


class EpdmsTest(unittest.TestCase):
    def test_formula(self):
        row = dict.fromkeys(SUBSCORES, 1.0)
        self.assertAlmostEqual(epdms(row), 100)
        self.assertAlmostEqual(epdms({**row, 'lane_keeping': 0}), 100 * 12 / 14)
        self.assertAlmostEqual(epdms({**row, 'driving_direction_compliance': 0.5}), 50)
        self.assertEqual(epdms({**row, 'drivable_area_compliance': 0}), 0)

    def test_filter_only_raises_the_score(self):
        for path in (ROOT / 'results').glob('*/epdms_scores.csv'):
            with path.open() as f:
                for row in csv.DictReader(f):
                    self.assertAlmostEqual(epdms(row), float(row['epdms']))
                    self.assertGreaterEqual(float(row['epdms']), float(row['unfiltered_score']) - 1e-6)

    def test_retained(self):
        base = {**dict.fromkeys(SUBSCORES, 0.95), 'epdms': 80.0}
        self.assertTrue(retained(base, {**base, 'epdms': 78.5}))
        self.assertFalse(retained(base, {**base, 'epdms': 77.0}))
        self.assertFalse(retained(base, {**base, 'no_at_fault_collisions': 0.90}))


if __name__ == '__main__':
    unittest.main()
